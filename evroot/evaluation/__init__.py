from evroot.evaluation.basic_metrics import basic_metrics
from evroot.evaluation.compare_streams import compare_streams
from evroot.evaluation.event_voxel import event_count_map, event_voxel_grid
from evroot.evaluation.visualize_events import render_event_video, visualize_count_map

# Dense-frame oracle / matching are gate-only; import explicitly from
# evroot.evaluation.dense_frame_oracle / event_matching / convergence.
# Do not wire them into the direct tangent pipeline.
