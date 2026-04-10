from pydantic import BaseModel


class FlagSet(BaseModel):
    generate_toy_tf                 : bool = False
    normalize_tf                    : bool = False
    image_restoration_tf            : bool = False
    start_segmentation_tf           : bool = False
    load_data_tf                    : bool = False
    viewer_live_updates_tf          : bool = False
    show_raw_tf                     : bool = True    
    live_view_tf                    : bool = False
    show_masks_tf                   : bool = True
    build_cells_tf                  : bool = False
    build_cluster_mask_tf           : bool = False
    show_relabeled_cell_mask_tf     : bool = True
    show_cluster_mask_tf            : bool = True
    build_cluster_assignment_tf     : bool = False
    show_centroids_tf               : bool = True
    show_polarisations_vector_tf    : bool = True
    show_radial_vector_tf           : bool = True
    build_lumen_tf                  : bool = False
    show_lumen_mask_tf              : bool = True
    contact_analysis_tf             : bool = False
    show_combined_cluster_mask_tf   : bool = True
    cellpose_cluster_segmentation_tf: bool = False
    show_relabeled_nuclei_mask_tf   : bool = True