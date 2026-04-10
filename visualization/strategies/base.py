class VisualizationStrategy:
    def visualize(self, viewer, ctx):
        """
        viewer : napari.Viewer
        ctx    : RunContext (Zugriff auf Registry)
        """
        raise NotImplementedError