extern "C"
{
	// ---------------------------------------------------------------------------------------------
	// Elliptical Gaussian pRF (gem.model.prf_elliptical_model) and its derivatives.
	//
	// Points are (x, y, s, e1, e2): s = sqrt(sigma_major * sigma_minor) and (e1, e2) = eps (cos 2theta, sin 2theta)
	// with eps = ln(sigma_major / sigma_minor). The covariance is s^2 exp(E), E = [[e1, e2], [e2, -e1]], so
	// with E^2 = eps^2 I the precision is
	//
	//     Lambda = (cosh(eps) I - sinh(eps)/eps E) / s^2
	//
	// and the pRF is G = exp(-Q/2), Q = d' Lambda d, d = (x - mu_x, y - mu_y). A round pRF is e = 0 (no periodic
	// or degenerate parameter). With g = sinh(eps)/eps, h = (eps cosh(eps) - sinh(eps)) / eps^3 (series below
	// 1e-4), r2 = |d|^2 and qE = e1 (dx^2 - dy^2) + 2 e2 dx dy:
	//
	//     Q        = (cosh(eps) r2 - g qE) / s^2
	//     dG/dmu   = G Lambda d
	//     dG/ds    = G Q / s
	//     dG/de1   = -G (g e1 r2 - h e1 qE - g (dx^2 - dy^2)) / (2 s^2)
	//     dG/de2   = -G (g e2 r2 - h e2 qE - 2 g dx dy) / (2 s^2)
	//
	// Thread mapping as in gaussian_kernel.cu: consecutive threads over consecutive pixels of one curve, one
	// block-row per pRF point, grid-stride over the points.
	// ---------------------------------------------------------------------------------------------

	__device__ double ellipse_term(int which, double dx, double dy, double s, double e1, double e2)
	{
		const double eps2 = e1 * e1 + e2 * e2;
		const double eps = sqrt(eps2);
		const double f = cosh(eps);
		double g, h;
		if (eps < 1e-4) {
			g = 1.0 + eps2 / 6.0;
			h = 1.0 / 3.0 + eps2 / 30.0;
		} else {
			g = sinh(eps) / eps;
			h = (eps * f - sinh(eps)) / (eps * eps2);
		}
		const double inv_s2 = 1.0 / (s * s);
		const double r2 = dx * dx + dy * dy;
		const double qE = e1 * (dx * dx - dy * dy) + 2.0 * e2 * dx * dy;
		const double Q = inv_s2 * (f * r2 - g * qE);
		const double G = exp(-0.5 * Q);
		switch (which) {
			case 0: return G;
			case 1: return G * inv_s2 * (f * dx - g * (e1 * dx + e2 * dy));
			case 2: return G * inv_s2 * (f * dy - g * (e2 * dx - e1 * dy));
			case 3: return G * Q / s;
			case 4: return -0.5 * G * inv_s2 * (g * e1 * r2 - h * e1 * qE - g * (dx * dx - dy * dy));
			default: return -0.5 * G * inv_s2 * (g * e2 * r2 - h * e2 * qE - 2.0 * g * dx * dy);
		}
	}

#define ELLIPSE_KERNEL(NAME, WHICH)                                                                          \
	__global__ void NAME(double* result_curves, double* prfPointsArgsFlatArr, double* stimulus_vf_points_x,     \
	                     double* stimulus_vf_points_y, int num_dimensions, int nStimulusRows, int nStimulusCols,  \
	                     int numTotalCurves)                                                                      \
	{                                                                                                            \
		const int numPixels = nStimulusRows * nStimulusCols;                                                     \
		const int pixIdx = blockIdx.x * blockDim.x + threadIdx.x;                                                \
		if (pixIdx >= numPixels) return;                                                                         \
		const int stim_vf_row = pixIdx / nStimulusCols;                                                          \
		const double y = stimulus_vf_points_y[stim_vf_row];                                                      \
		const double x = stimulus_vf_points_x[pixIdx - stim_vf_row * nStimulusCols];                             \
		for (int p = blockIdx.y; p < numTotalCurves; p += gridDim.y)                                             \
		{                                                                                                        \
			const double* q = prfPointsArgsFlatArr + (size_t)p * num_dimensions;                                 \
			result_curves[(size_t)p * (size_t)numPixels + (size_t)pixIdx] =                                      \
				ellipse_term(WHICH, x - q[0], y - q[1], q[2], q[3], q[4]);                                       \
		}                                                                                                        \
	}

	ELLIPSE_KERNEL(egc_value_kernel, 0)
	ELLIPSE_KERNEL(egc_dx_kernel, 1)
	ELLIPSE_KERNEL(egc_dy_kernel, 2)
	ELLIPSE_KERNEL(egc_ds_kernel, 3)
	ELLIPSE_KERNEL(egc_de1_kernel, 4)
	ELLIPSE_KERNEL(egc_de2_kernel, 5)
}
