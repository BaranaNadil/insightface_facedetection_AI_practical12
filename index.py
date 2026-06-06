import cv2
from insightface.app import FaceAnalysis

import numpy

faceAnalysis = FaceAnalysis(name="buffalo_l")
faceAnalysis.prepare(ctx_id=0, det_size=(640, 640))

img1 = cv2.imread("person1.jpg")
img2 = cv2.imread("groupPhoto.jpg")


facesA = faceAnalysis.get(img1)
faceA = facesA[0]

facesB = faceAnalysis.get(img2)
faceB = facesB[15]

code1 = faceA.embedding
code2 = faceB.embedding

best_match = None
minimumDistance = float('inf')

for i in facesB:
    # Compare the embedding of the target person with each face in the group
    dis = numpy.linalg.norm(code1 - i.embedding)
    if dis < minimumDistance:
        minimumDistance = dis 
        best_match = i

print(f"Best match distance: {minimumDistance}")

if best_match:
    # Extract coordinates and draw the rectangle on the group photo
    x1, y1, x2, y2 = map(int, best_match.bbox)
    cv2.rectangle(img2, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imshow("Found Face", img2)
    cv2.waitKey(0)