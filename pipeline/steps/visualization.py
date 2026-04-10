# pipeline/steps/visualize.py
from core.context import RunContext
from visualization.vis_pipeline import VisualizerPipeline
from visualization.strategies.image import ImageLayerStrategy
#from visualization.strategies.segmentation import SegmentationMaskStrategy
#from visualization.strategies.clusters import ClusterMaskStrategy
#from visualization.strategies.polarization import PolarizationVectorStrategy

class NapariVisualizationStep:
    name = "visualize"

    def __init__(self, flags):
        self.flags = flags

    def run(self, ctx: RunContext):
        ctx.logger.info("-> visualize (Napari)")

        strategies = []

        # hier Flags/Config auswerten, was angezeigt werden soll
        if getattr(self.flags, "show_raw_tf", True):
            strategies.append(ImageLayerStrategy())

        #if getattr(self.flags, "show_masks_tf", True):
        #    strategies.append(SegmentationMaskStrategy())

        #if getattr(self.flags, "show_clusters_tf", False):
        #    strategies.append(ClusterMaskStrategy())

        #if getattr(self.flags, "show_polarization_tf", False):
        #    strategies.append(PolarizationVectorStrategy())

        # usw. für weitere Strategien

        if not strategies:
            ctx.logger.warning("[NapariVisualizationStep] Keine Strategien aktiviert, breche ab.")
            return

        pipeline = VisualizerPipeline(strategies)
        pipeline.run(ctx)
