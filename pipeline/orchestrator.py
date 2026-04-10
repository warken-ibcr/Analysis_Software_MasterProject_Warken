from core.flags import FlagSet
from core.context import RunContext
from core.registry import Keys

from pipeline.steps.load_data import LoadDataStep
from pipeline.steps.segment import SegmentStep
from pipeline.steps.visualization import NapariVisualizationStep
from pipeline.steps.build_cells import BuildCellsTableStep
from pipeline.steps.segment_cluster import SegmentClusterMasksStep
from pipeline.steps.build_cluster import BuildClusterAssignmentStep
from pipeline.steps.build_lumen import BuildLumenMasksStep
from pipeline.steps.contact_analysis import ContactAnalysisStep

def build_steps(flags: FlagSet):
    steps = []
    if flags.load_data_tf:
        steps.append(LoadDataStep())
    if flags.start_segmentation_tf:
        steps.append(SegmentStep())
    if flags.build_cells_tf:
        steps.append(BuildCellsTableStep())
    if flags.build_cluster_mask_tf:
        steps.append(SegmentClusterMasksStep())
    if flags.build_cluster_assignment_tf:
        steps.append(BuildClusterAssignmentStep())
    if flags.build_lumen_tf:
        steps.append(BuildLumenMasksStep())
    if flags.contact_analysis_tf:       
        steps.append(ContactAnalysisStep())
    return steps
    




def run_pipeline(ctx: RunContext, flags: FlagSet, on_step_finished=None):
    for step in build_steps(flags):
        ctx.logger.info(">> %s", step.name)
        missing = step.requires - set(ctx.registry.available_keys())
        if missing:
            raise RuntimeError(f"[{step.name}] missing inputs: {missing}")
        step.run(ctx)
        produced_ok = step.produces <= set(ctx.registry.available_keys())
        if not produced_ok:
            raise RuntimeError(f"[{step.name}] did not produce: {step.produces}")
        if on_step_finished is not None:
            on_step_finished(step, ctx)
    return ctx