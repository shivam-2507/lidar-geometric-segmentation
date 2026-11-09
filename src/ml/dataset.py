# Placeholder for loading and batching calibrated Waymo points and aligned labels.
# Reuse existing component/cache helpers, matching_component_row(), and
# convert_waymo_frame(); supply both TOP pixel poses and vehicle pose.
# Handle each return with its own ranges, labels, and valid-pixel mask.
# Preserve row-major point/feature/label alignment and original semantic IDs.
