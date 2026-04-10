# visualization/pipeline.py
import napari
from abc import ABC, abstractmethod

class VisualizationStrategy(ABC):
    """Basisklasse für alle Visualisierungsstrategien."""

    @abstractmethod
    def visualize(self, viewer: "napari.Viewer", ctx) -> None:
        """Layer in den Viewer hinzufügen."""
        ...


class CompositeVisualization(VisualizationStrategy):
    def __init__(self, strategies):
        self.strategies = strategies

    def visualize(self, viewer, ctx):
        for strat in self.strategies:
            strat.visualize(viewer, ctx)


class VisualizerPipeline:
    """Mini-Pipeline für Napari-Visualisierung."""

    def __init__(self, strategies):
        self.strategies = strategies

    def run(self, ctx):
        viewer = napari.Viewer()
        composite = CompositeVisualization(self.strategies)
        composite.visualize(viewer, ctx)
        napari.run()
