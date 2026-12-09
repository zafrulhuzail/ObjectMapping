from dataclasses import dataclass


@dataclass
class AnalysisConfig:
    space: str = "world"
    units_to_meters: float = 1.0
    weld_relative_tolerance: float = 1e-7
    section_count: int = 13
    sample_count: int = 5000
    seed: int = 42
    normal_angle_degrees: float = 15.0
    circularity_threshold: float = 0.88
    rectangularity_threshold: float = 0.9
    symmetry_scale: float = 0.05
    protrusion_quantile: float = 0.15
    protrusion_extension_fraction: float = 0.08
    protrusion_max_perpendicular_fraction: float = 0.7
    protrusion_cluster_radius: float = 0.045
    minimum_protrusion_samples: int = 20
    cavity_probe_count: int = 12
    shallow_depression_fraction: float = 0.2
    up_axis: int = 1

    def validate(self):
        for count in [self.section_count,self.sample_count,self.cavity_probe_count,self.minimum_protrusion_samples]:
            if not isinstance(count,int) or count<1:raise ValueError('Sampling and count thresholds must be positive integers')
        if self.space not in ["world", "local"]:
            raise ValueError("space must be world or local")
        if not self.units_to_meters > 0 or not 0 < self.weld_relative_tolerance < 0.01:
            raise ValueError("Invalid units or weld tolerance")
        if self.section_count < 3 or self.sample_count < 100:
            raise ValueError("At least three sections and 100 samples required")
        if not 0 < self.protrusion_quantile < .5 or not 0 < self.normal_angle_degrees < 45:
            raise ValueError("Invalid quantile or angle threshold")
        if self.up_axis not in [0,1,2]:
            raise ValueError("up_axis must be 0, 1 or 2")
