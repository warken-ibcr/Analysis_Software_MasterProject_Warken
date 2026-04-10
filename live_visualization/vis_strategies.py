from live_visualization.live_controller import start_live_pipeline
from visualization.strategies.image import ImageLayerStrategy
from visualization.strategies.masks import SegmentationMaskStrategy
from visualization.strategies.cell_mask import RelabeledCellMaskStrategy
from visualization.strategies.cluster_mask import ClusterMaskStrategy
from visualization.strategies.centroids import ShowCentroidsStrategy
from visualization.strategies.polarisation_vector import PolarizationVectorStrategy
from visualization.strategies.radial_vector import RadialVectorStrategy
from visualization.strategies.lumen_mask import LumenMaskStrategy
from visualization.strategies.combined_cluster_mask import CombinedClusterMaskStrategy
from visualization.strategies.relabeled_nuclei_mask import RelabeledNucleiMaskStrategy



def build_live_strategies(flags):
    """Erzeuge eine Liste von Visualisierungsstrategien abhängig von den Flags."""
    strategies = []
    if getattr(flags, "show_raw_tf", True):
        strategies.append(ImageLayerStrategy())
    if getattr(flags, "show_masks_tf", True):
        strategies.append(SegmentationMaskStrategy())
    if getattr(flags, "show_relabeled_cell_mask_tf", False):
        strategies.append(RelabeledCellMaskStrategy())
    if getattr(flags, "show_cluster_mask_tf", False):   
        strategies.append(ClusterMaskStrategy())
    if getattr(flags, "show_centroids_tf", True):
        strategies.append(ShowCentroidsStrategy())
    if getattr(flags, "show_polarisations_vector_tf", False):   
        strategies.append(PolarizationVectorStrategy())
    if getattr(flags, "show_radial_vector_tf", False):
        strategies.append(RadialVectorStrategy())
    if getattr(flags, "show_lumen_mask_tf", False):
        strategies.append(LumenMaskStrategy())
    if getattr(flags, "show_combined_cluster_mask_tf", False):
        strategies.append(CombinedClusterMaskStrategy())
    if getattr(flags, "show_relabeled_nuclei_mask_tf", False):
        strategies.append(RelabeledNucleiMaskStrategy())
    
    # usw.
    return strategies