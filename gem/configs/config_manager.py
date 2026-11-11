# -*- coding: utf-8 -*-
"""
"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2023-2025, Medical University of Vienna",
"@Desc    :   None",

"""

import json
import os
from enum import Enum
import xmltodict

class RunType(Enum):
    ANALYSIS = 1
    SIMULATION = 2

class ConfigurationWrapper:
    config_data = None

    @classmethod
    def __read_xml_file(cls, run_type: RunType = None, config_filepath : str = None):
        script_dir = os.path.dirname(os.path.realpath(__file__))  # Get the directory of the script
        
        if config_filepath is not None:
            config_file_path = config_filepath
        else:
             config_file_path = os.path.join(script_dir, "default_config", "default_config.xml") # default config file path

        if os.path.isfile(config_file_path):
            with open(config_file_path) as xml_file:            
                config_data_dict = xmltodict.parse(xml_file.read())
                xml_file.close()            

                 # XML to JSON data conversion
                str_config_data = json.dumps(config_data_dict)
                json_config_data = json.loads(str_config_data)
                cls.config_data = json_config_data.get("root")
        else:
            print("Config file not found. Make sure it's located in the same directory as the script.")    

    @classmethod
    def parse_attrs(cls, node, types=None):
        """Extracts attributes (removes '@'), converts values using types dict if provided."""
        if node is None:
            return {}
        types = types or {}
        return {
            k.lstrip("@"): types.get(k.lstrip("@"), str)(v)
            for k, v in node.items()
            if k.startswith("@")
        }  

    @classmethod
    def load_configuration(cls, run_type: RunType = None, config_filepath : str = None):
        # if cls.config_data is None: #NOTE: This sometimes lead to unpredictable results, to be on safe side, always load the configuration
        cls.__read_xml_file(run_type, config_filepath) 
            # # cls._read_json_file(run_type)

        # path_to_append
        cls.path_to_append = cls.config_data.get("path_to_append")

        # Input data source
        # ...BIDS
        cls.bids = (cls.config_data.get("input_datasrc")).get("BIDS") # sample: {'@enable': 'True', 'basepath': 'D:/results/fmri/generic/', 'analysis': None, 'sub': None, 'ses': None}
        # ...Non-BIDS i.e. direct filepaths
        cls.fixed_paths = (cls.config_data.get("input_datasrc")).get("fixed_paths")

        # result_file_path
        cls.result_file_path = cls.config_data.get("result_file_path")        

        # results
        #cls.results = cls.config_data.get("results")
        cls.results = (cls.config_data.get("input_datasrc")).get("fixed_paths").get("results")
        if cls.results is not None:
            cls.results['output_format'] = cls.results.get('@output_format', 'hdf5')

        # ...overwrite/skip mode for existing results ("true" | "false" | "skip")
        # results_anaylsis_id may be a dict (has attributes) or a bare string (no attributes)
        rai = cls.bids.get("results_anaylsis_id") if cls.bids else None
        overwrite_attr = rai.get("@overwrite") if isinstance(rai, dict) else None
        cls.overwrite_mode = (overwrite_attr or "false").lower()

        # PRF Model
        cls.pRF_model_details = cls.config_data.get("pRF_model")

        # Stimulus
        cls.stimulus = cls.config_data.get("stimulus")
        # ...subnodes of stimulus
        high_temp_res_node = cls.stimulus.get("high_temporal_resolution", {})
        cls.stimulus_high_temporal_resolution = cls.parse_attrs(high_temp_res_node, {
            "enable": lambda v: v.lower() == "true",
            "num_frames_downsampled": int,
            "slice_time_ref": float
        })
        
        # Measure Data
        cls.measured_data = cls.config_data.get("measured_data")
        
        # Search Space
        cls.search_space = cls.config_data.get("search_space")

        # ...whether to write debug info or not
        search_space_attrs = cls.parse_attrs(cls.search_space, {
            "write_debug_info": lambda v: v.lower() == "true"
        })
        cls.write_debug_info = search_space_attrs.get("write_debug_info", False)  

        # Concatenated runs
        cls.concatenated_runs = cls.config_data.get("concatenated_runs")        

        # Test Space
        cls.test_space = cls.config_data.get("test_space")

        # Noise
        cls.noise = cls.config_data.get("noise")           

        # GPU
        cls.gpu = cls.config_data.get("gpu")           

        # Enable/disable Refine fitting  
        refine_fitting_node_params = cls.parse_attrs(cls.config_data.get("refine_fitting", {}), {
            "enable": lambda v: v.lower() == "true",
            "refinefit_on_gpu": lambda v: v.lower() == "true",
            "trust_region_steps": float,
            "derivatives": str,
        })
        cls.refine_fitting_enabled = refine_fitting_node_params['enable']
        cls.is_refinefit_on_gpu = refine_fitting_node_params['refinefit_on_gpu']
        # Longest move of the refined fit from its grid point, in grid steps per parameter; a longer step
        # is shortened along its direction before the worse-error test. 0 disables it (pre-0.3 behaviour).
        # Absent in older configs -> default 1 grid step (see gem/core/quadratic_refine.trust_region_clip).
        cls.refine_trust_region_steps = refine_fitting_node_params.get('trust_region_steps', 1.0)
        # Derivative signals for the fine fit: "precomputed" for the whole grid at setup on the GPUs (GEM's original way),
        # "host" for the whole grid at setup in host memory (on_demand if they do not fit), "on_demand" per batch at the
        # winners' neighbours only (gem.fitting.derivatives), "none": the quadratic is fitted to the neighbours' scores
        # alone (as for a model without derivatives), or "auto": precomputed where they fit on the GPUs beside the
        # signals, else host, else on demand (GEMpRFAnalysis.place). Absent -> auto.
        cls.refine_derivatives = refine_fitting_node_params.get('derivatives', 'auto')
        # Staged search (gem.fitting.staged_fit) for the models that allow it: the Gaussian grid search first, then the
        # model's grid within +-window_steps grid steps of each vertex's winner. Absent -> off (the full grid search).
        # host_cache: the model's signals in host memory (gem.fitting.derivatives.HostCachedSignals): "auto" (float64,
        # float32 if only that fits; "true" too), "float32", or "off" ("false" too).
        cls.staged_search = {"enable": False, "window_steps": 3, "host_cache": "auto"}
        cls.staged_search.update(cls.parse_attrs(cls.config_data.get("staged_search", {}), {
            "enable": lambda v: v.lower() == "true", "window_steps": int,
            "host_cache": lambda v: {"true": "auto", "false": "off"}.get(v.lower(), v.lower())}))
        if cls.staged_search["host_cache"] not in ("auto", "float32", "off"):
            raise ValueError(f"staged_search/@host_cache must be auto, float32 or off, not {cls.staged_search['host_cache']!r}")
        if cls.refine_derivatives not in ('auto', 'precomputed', 'host', 'on_demand', 'none'):
            raise ValueError(f"refine_fitting/@derivatives must be 'auto', 'precomputed', 'host', 'on_demand' or 'none', "
                             f"not {cls.refine_derivatives!r}")
        # Precision of the grid search's scores (gem.fitting.grid_search): "float64", or "float32": the model's signals
        # kept and multiplied in float32 (half the memory; V100 2x, GeForce cards ~30x the float64 rate), only the winner
        # taken from them -- its score, the neighbours' scores, the fine fit and R^2 stay float64. Absent -> float64.
        cls.search_precision = cls.parse_attrs(cls.config_data.get("grid_search", {}), {"precision": str}).get("precision", "float64")
        if cls.search_precision not in ("float64", "float32"):
            raise ValueError(f"grid_search/@precision must be float64 or float32, not {cls.search_precision!r}")
     
        # Optional analysis params
        opt_node = cls.search_space.get("optional_analysis_params", {})
        cls.optional_analysis_params = cls.parse_attrs(opt_node, {
            "enable": lambda v: v.lower() == "true",
            "filepath": str
        })

        # ...subnodes of optional_analysis_params
        for key in ["hrf", "sigmas", "spatial_grid_xy"]:
            subnode = opt_node.get(key, {})  # <--- get from original XML dict
            cls.optional_analysis_params[key] = cls.parse_attrs(subnode, {
                "use_from_file": lambda v: v.lower() == "true",
                "key": str
            })   

        # default spatial grid
        cls.default_spatial_grid = cls.parse_attrs(cls.search_space.get("default_spatial_grid"), {
            "visual_field_radius": float,
            "num_horizontal_prfs": int,
            "num_vertical_prfs": int,
            "min_coverage": float,
        })
        # grid points whose pRF lies less than this fraction on the stimulus are dropped (0 = keep all);
        # absent in older configs -> 0.1 (see GEMpRFAnalysis.cut_low_coverage_grid_points)
        cls.default_spatial_grid.setdefault("min_coverage", 0.1)

        # default sigmas
        cls.default_sigmas = cls.parse_attrs(cls.search_space.get("default_sigmas"), {
            "num_sigmas": int,
            "min_sigma": float,
            "max_sigma": float
        })
        # DoG model only: surround sigmas, log-spaced (absent -> 16 values from 1 to 16 deg)
        cls.default_surround_sigmas = {"num_sigmas": 16, "min_sigma": 1.0, "max_sigma": 16.0}
        cls.default_surround_sigmas.update(cls.parse_attrs(cls.search_space.get("default_surround_sigmas"), {
            "num_sigmas": int, "min_sigma": float, "max_sigma": float}))
        # CSS model only: exponents, log-spaced (absent -> 8 values from 0.05 to 1; Kay et al. 2013: V1 ~0.3, V2-hV4 ~0.06-0.1)
        # fixed_exponent: n held at this value instead of fitted (absent or empty -> fitted)
        cls.default_exponents = {"num_exponents": 8, "min_exponent": 0.05, "max_exponent": 1.0, "fixed_exponent": None}
        cls.default_exponents.update(cls.parse_attrs(cls.search_space.get("default_exponents"), {
            "num_exponents": int, "min_exponent": float, "max_exponent": float,
            "fixed_exponent": lambda v: float(v) if v.strip() else None}))
        # DN model only: normalization gains C = c/d, log-spaced (absent -> 7 values from 5 to 2000; realistic DN pRFs on a
        # bar stimulus, from measured DoG and CSS values via prfmodel's init_div_norm_from_dog_css: ~7-1400)
        cls.default_normalization_gains = {"num_gains": 7, "min_gain": 5.0, "max_gain": 2000.0}
        cls.default_normalization_gains.update(cls.parse_attrs(cls.search_space.get("default_normalization_gains"), {
            "num_gains": int, "min_gain": float, "max_gain": float}))
        # elliptical Gaussian only: ellipticity grid (e1, e2) up to the largest aspect ratio (absent -> 7 values each, up
        # to 3; measured early-visual pRFs have aspect ratios below ~2, Lerma-Usabiaga et al. 2021)
        cls.default_ellipticities = {"num_ellipticities": 7, "max_aspect_ratio": 3.0}
        cls.default_ellipticities.update(cls.parse_attrs(cls.search_space.get("default_ellipticities"), {
            "num_ellipticities": int, "max_aspect_ratio": float}))

        # default hrf
        cls.default_hrf = cls.parse_attrs(cls.search_space.get("default_hrf"), {
            "t": lambda v: tuple(map(float, v.strip("()").split(","))),  # expects a string like "(0, 45)"
            "TR": lambda v: float(v) if v.replace('.', '', 1).isdigit() else None,
            "peak_delay": float,
            "under_shoot_delay": float,
            "peak_disp": float,
            "under_disp": float,
            "peak_to_undershoot": float,
            "normalize": lambda v: v.lower() == "true"
        })

        # nDCT
        nDCT_node = cls.search_space.get("nDCT", {})
        cls.nDCT = cls.parse_attrs(nDCT_node, {
            "value": int
        }).get("value", 1)  # default to 1 if not specified

        print("Successfully read the config file. ")
        if cls.optional_analysis_params['enable']:
            print(f"Analysis params from file: {', '.join(k for k,v in cls.optional_analysis_params.items() if isinstance(v, dict) and v.get('use_from_file', False)) or 'None'}")

# Usage:
if __name__ == "__main__":
    ConfigurationWrapper.load_configuration(RunType.ANALYSIS)

    # Access the configuration parameters using the class itself
    print(f"Visual Field Size: {ConfigurationWrapper.path_to_appended}")
    print(f"Stimulus: {ConfigurationWrapper.stimulus}")
