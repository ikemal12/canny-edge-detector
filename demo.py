# Credit: OpenCV Python Canny Edge Detection - Kevin Wood (https://www.youtube.com/watch?v=PS7zHKwXWRM)

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def callback(input):
    pass

def cannyEdge():
    root = os.getcwd()
    image_path = os.path.join(root, 'images', 'tesla.jpg')
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    height, width, _ = img.shape
    scale = 4/5
    heightScale = int(height * scale)
    widthScale = int(width * scale)
    img = cv2.resize(img, (widthScale, heightScale), interpolation=cv2.INTER_LINEAR)

    winname = "canny"
    cv2.namedWindow(winname)
    cv2.createTrackbar("minThres", winname, 0, 255, callback)
    cv2.createTrackbar("maxThres", winname, 0, 255, callback)

    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        minThres = cv2.getTrackbarPos("minThres", winname)
        maxThres = cv2.getTrackbarPos("maxThres", winname)
        cannyEdge = cv2.Canny(img, minThres, maxThres)
        cv2.imshow(winname, cannyEdge)

    cv2.destroyAllWindows()

if __name__ == "__main__":
    cannyEdge()
