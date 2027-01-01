import torch
import torch.nn as nn
from flash_stu.utils.stu_utils import convolve, flash_convolve

try:
    from flashfftconv import FlashFFTConv
    flash_fft_available = True
except ImportError:
    flash_fft_available = False


class STU(nn.Module):
    _version = 2  # v1 projected both signs with M_filters.

    def __init__(self, config, phi, n, feature_dim=None, *, init_weights=True) -> None:
        super(STU, self).__init__()
        self.config = config
        self.register_buffer('phi', phi, persistent=False)
        self.n = n
        self.K = config.num_eigh
        self.d_in = feature_dim if feature_dim is not None else config.n_embd
        self.d_out = feature_dim if feature_dim is not None else config.n_embd
        self.use_hankel_L = config.use_hankel_L
        self.use_approx = config.use_approx
        self.flash_fft = (
            FlashFFTConv(self.n, dtype=torch.bfloat16)
            if config.use_flash_fft and flash_fft_available
            else None
        )

        # Pre-compute and cache sign alternation tensors (avoids re-creation every forward call)
        seq_len = phi.shape[0]
        sgn = torch.full((1, seq_len, 1), 1, device=phi.device)
        sgn[:, 1::2] *= -1
        self.register_buffer('sgn', sgn, persistent=False)

        if self.flash_fft:
            from flash_stu.utils.numerics import nearest_power_of_two
            padded_len = nearest_power_of_two(seq_len, round_up=True)
            flash_sgn = torch.full((1, 1, padded_len), 1, device=phi.device)
            flash_sgn[:, :, 1::2] = -1
            self.register_buffer('flash_sgn', flash_sgn, persistent=False)

        # Pre-compute FFT of filters for non-approx mode (phi is fixed)
        if not self.use_approx:
            return_both = not self.use_hankel_L
            if return_both:
                phi_fft = torch.fft.rfft(
                    phi.view(1, -1, self.K, 1, 1).to(torch.float32), n=n, dim=1
                )
            else:
                phi_fft = torch.fft.rfft(
                    phi.view(1, -1, self.K, 1).to(torch.float32), n=n, dim=1
                )
            self.register_buffer('phi_fft', phi_fft, persistent=False)

        if self.use_approx:
            self.M_inputs = nn.Parameter(
                torch.empty(self.d_in, self.d_out, dtype=config.torch_dtype)
            )
            self.filter_mode = getattr(config, "filter_mode", "independent")
            if self.filter_mode not in ("independent", "split", "legacy"):
                raise ValueError(f"Unknown filter_mode: {self.filter_mode}")
            dual = not self.use_hankel_L and self.filter_mode != "legacy"
            split = dual and self.filter_mode == "split"
            if split and self.K < 2:
                raise ValueError("split requires at least two spectral filters")
            if self.filter_mode == "legacy":
                self._version = 1
            self.M_filters = nn.Parameter(
                torch.empty((self.K + 1) // 2 if split else self.K, self.d_out, dtype=config.torch_dtype)
            )
            if dual:
                self.M_filters_minus = nn.Parameter(
                    torch.empty(self.K // 2 if split else self.K, self.d_out, dtype=config.torch_dtype)
                )
        else:
            self.M_phi_plus = nn.Parameter(
                torch.empty(self.K, self.d_in, self.d_out, dtype=config.torch_dtype)
            )
            if not self.use_hankel_L:
                self.M_phi_minus = nn.Parameter(
                    torch.empty(self.K, self.d_in, self.d_out, dtype=config.torch_dtype)
                )

        if init_weights:
            self.reset_parameters()

    def reset_parameters(self):
        for weight in self.parameters(recurse=False):
            nn.init.xavier_normal_(weight)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # A v1 projection is equivalent to two initially equal matrices.
        # Clone even for assign=True so the signs can learn independently.
        if (self.use_approx and not self.use_hankel_L and self.filter_mode == "independent"
                and local_metadata.get("version", 1) < 2 and prefix + "M_filters" in state_dict
                and prefix + "M_filters_minus" not in state_dict):
            state_dict[prefix + "M_filters_minus"] = state_dict[prefix + "M_filters"].clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        use_tiling = (
            self.use_approx and 
            (self.config.d_in_tile is not None or self.config.d_out_tile is not None)
        )
        if use_tiling:
            return self._forward_tiled(x, self.config.d_in_tile, self.config.d_out_tile)
        else:
            return self._forward_standard(x)

    def _forward_standard(self, x: torch.Tensor) -> torch.Tensor:
        # Only compute both branches if we need them (standard Hankel)
        return_both = not self.use_hankel_L

        if self.use_approx:
            return self._project_channels(x, slice(None))

        # Convolve inputs and filters, using cached phi_fft
        if self.flash_fft:
            U_plus, U_minus = flash_convolve(
                x, self.phi, self.flash_fft, self.use_approx, return_both,
                sgn=self.flash_sgn if return_both else None,
            )
        else:
            U_plus, U_minus = convolve(
                x, self.phi, self.n, self.use_approx, return_both,
                sgn=self.sgn, v_fft=self.phi_fft,
            )
        # Then, contract over the K and d_in dimensions
        spectral_plus = torch.tensordot(
            U_plus, self.M_phi_plus, dims=([2, 3], [0, 1])
        )
        if return_both:
            spectral_minus = torch.tensordot(
                U_minus, self.M_phi_minus, dims=([2, 3], [0, 1])
            )

        return spectral_plus if self.use_hankel_L else spectral_plus + spectral_minus


    def _forward_tiled(
        self, 
        x: torch.Tensor, 
        d_in_tile: int = None, 
        d_out_tile: int = None
    ) -> torch.Tensor:
        """
        Tile output channels while retaining all input contributions.
        """
        if not self.use_approx:
            raise NotImplementedError("Tiling only supported for use_approx=True")
        
        if self.d_in != self.d_out:
            raise NotImplementedError(
                f"Tiling requires d_in == d_out for dimension matching in convolution. "
                f"Got d_in={self.d_in}, d_out={self.d_out}"
            )
        
        d_out_tile = d_out_tile or self.d_out
        d_in_tile = d_in_tile or self.d_in
        tile_size = min(d_in_tile, d_out_tile)
        
        if tile_size >= self.d_in:
            return self._forward_standard(x)
        
        return torch.cat([
            self._project_channels(x, slice(i, i + tile_size))
            for i in range(0, self.d_out, tile_size)
        ], dim=-1)

    def _project_channels(self, x: torch.Tensor, channels: slice) -> torch.Tensor:
        x_proj = x @ self.M_inputs[:, channels]
        # Eigenvalues are ascending. In split mode use the dominant modes
        # for each sign. Combine at lag l before the FFT by linearity.
        phi_proj = self.phi[:, -self.M_filters.size(0):] @ self.M_filters[:, channels]
        if hasattr(self, "M_filters_minus"):
            minus = self.M_filters_minus[:, channels]
            phi_proj = phi_proj + self.sgn[0] * (self.phi[:, -minus.size(0):] @ minus)

        return_both = not self.use_hankel_L and self.filter_mode == "legacy"
        if self.flash_fft:
            spectral_plus, spectral_minus = flash_convolve(
                x_proj, phi_proj, self.flash_fft, self.use_approx, return_both,
                sgn=self.flash_sgn if return_both else None,
            )
        else:
            spectral_plus, spectral_minus = convolve(
                x_proj, phi_proj, self.n, self.use_approx, return_both,
                sgn=self.sgn,
            )

        return spectral_plus if not return_both else spectral_plus + spectral_minus
