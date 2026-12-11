# Camera calibration

1. Mount the camera rigidly and select a frame that shows the visible conveyor planar surface.
2. Draw the conveyor polygon just inside the moving surface boundary, excluding rails and every static overlay. Draw the belt motion polygon within that region where visible texture is likely to remain unobstructed.
3. Set two counting-line endpoints across the object path. Select the downstream direction.
4. Measure a planar rectangle on the belt. Enter its visible length in the travel direction and its width in centimeters. Click four image corners in the order upstream near top, downstream near top, downstream opposite edge, upstream opposite edge. The first edge defines positive world travel.
5. Save the configuration. Start a fresh session after changing geometry.

The image-to-world homography maps those corners to (0, 0), (length, 0), (length, width), and (0, width). Pixel-space metrics use the resized processing image. Calibrated metrics use centimeters per second. Verify scale and direction using a known displacement before relying on physical readings. Elevated objects, contact-point ambiguity, lens distortion, and incorrect corner placement introduce systematic error. Speed magnitude is the norm of the median velocity vector. Belt speed and slip use its signed projection along the conveyor axis.

