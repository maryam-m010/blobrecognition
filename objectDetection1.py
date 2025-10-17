import cv2
import numpy as np
img = cv2.imread("blobs.png", 0)

params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 100
#only detect blobs that have an area greater than 100 pixels.
# This helps eliminate noise or tiny dots.

params.filterByCircularity = True
params.minCircularity = 0.9
#a perfect circle has the circularity of 1.0.
# Setting minCircularity = 0.9 means it only detects blobs that are almost perfectly circular

params.filterByConvexity = True
params.minConvexity - 0.2
#helps to filter out irregular shapes.
#Minimum convexity of 0.2 allows slightly irregular circles to pass.

params.filterByInertia = True
params.minInertiaRatio = 0.01
#inertia ratio is related to how elongated the shape is. 
#A perfect circle has an inertia ratio of 1; elongated shapes have lower values. 
#Setting 0.01 means youre allowing slightly elongated shapes.

a = cv2.SimpleBlobDetector_create(params)
detector = a.detect(img)
blobs = cv2.drawKeypoints(img, detector,np.zeros((1,1)), (255, 0, 0), cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

numberOfBlobs = len(detector)
txt = "Number of circular blobs:" + str(numberOfBlobs)
cv2.putText(blobs, txt, (20,20), cv2.FONT_HERSHEY_TRIPLEX, 1, (0, 255, 0), 2)

cv2.imshow("detecting blobs", blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()