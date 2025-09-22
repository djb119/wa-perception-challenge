## Methodology

- Transforms camera (X, Y, Z) trajectory into absolute ground-frame trajectory with inverse rotation matrix using relative change in yaw across each frame 
- Uses thresholding + CSRT tracking for detection of golf cart
- YOLOv8n-based tracking for people and extra traffic lights


## Assumptions

- Code: file structure is correct, (most) data formatted & read properly, etc.
- Z-values (height) for **all** tracked objects stay constant
- Car pitch & roll stays zero throughout all motion

## Results
I'm fairly satisfied with the results, particularly given my lack of prior experience.  Despite the errors and imperfections, my final output is much closer to the examples than what I'd originally expected it would be.

I found it surprisingly difficult to transform the observed camera coordinates to absolute, ground-frame coordinates with fixed axes, but I feel that my approach yielded reasonably accurate results. Additionally, I couldn't help but notice significant discrepancies between the start & end positions of my graphs and the examples provided online.

## Known Issues
- __partB_tracked_objects.gif:__ Incomplete -- issues relate to those of object detection, but I'd love the opportunity to explain my thought process in the interview.
- __Code Clarity:__ Python isn't my language of choice, and my code clarity/quality definitely suffered with the time constraint. Given more time, I'd properly document my code and explore migrating it to C++, in which I have more experience. *(I'd originally intended to write my solution in C++, but encountered several critical problems building OpenCV and linking matplotlib on my machine.)*
- __Object Detection:__ The YOLO model I used to detect people & additional traffic lights skips objects across several frames, resulting in fragmentation and some warping/skipping weirdness in my second animated graph. Given more time, I would explore & attempt to fix this.