"""The pRF models GEM can fit, by their config name (pRF_model_details/model).

A new model is one PRFModel subclass plus one entry here; the run code has no per-model branches.
"""
from gem.model.prf_css_model import PRFCSSModel
from gem.model.prf_DoG_model import PRFDoGModel
from gem.model.prf_dn_model import PRFDNModel
from gem.model.prf_elliptical_model import PRFEllipticalModel
from gem.model.prf_gaussian_1d_model import PRFGaussian1DModel
from gem.model.prf_gaussian_model import PRFGaussianModel

MODELS = {model.config_name: model for model in (PRFGaussianModel, PRFGaussian1DModel, PRFDoGModel, PRFCSSModel, PRFDNModel, PRFEllipticalModel)}


def model_class(cfg):
    """The model class the config selects."""
    name = cfg.pRF_model_details['model']
    if name not in MODELS:
        raise ValueError(f"Invalid pRF model {name!r}; available: {', '.join(MODELS)}")
    return MODELS[name]
