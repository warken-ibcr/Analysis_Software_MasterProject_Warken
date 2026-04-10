# visualization/pipeline.py

from abc import ABC, abstractmethod

class VisualizationStrategy(ABC):
    @abstractmethod
    def visualize(self, viewer, ctx):
        """Fügt dem bestehenden Viewer Layer hinzu/aktualisiert."""
        ...


class CompositeVisualization(VisualizationStrategy):
    def __init__(self, strategies):
        self.strategies = strategies

    def visualize(self, viewer, ctx):
        for strat in self.strategies:
            strat.visualize(viewer, ctx)


class VisualizerPipeline:
    """
    Mini-Pipeline für Visualisierung.
    Achtung: erzeugt KEINEN neuen Viewer und ruft NICHT napari.run().
    """

    def __init__(self, strategies):
        self.strategies = strategies
        self.composite = CompositeVisualization(strategies)

    def update_viewer(self, viewer, ctx):
        """
        Wird aufgerufen, um den bestehenden Viewer entsprechend der aktuellen
        Registry-Daten zu aktualisieren.
        """
        self.composite.visualize(viewer, ctx)
