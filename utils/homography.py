import numpy as np
import cv2
import json

# checkerboard params
CHECKER_SIZE = (4,4)
SQUARE_SIZE = 0.912

img = cv2.imread("image2.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

ret, corners = cv2.findChessboardCorners(gray, CHECKER_SIZE)

if not ret:
    raise Exception("Nie wykryto wzorca checkerboard!")

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

objp = np.zeros((CHECKER_SIZE[0]*CHECKER_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[
    0:CHECKER_SIZE[0],
    0:CHECKER_SIZE[1]
].T.reshape(-1, 2)
objp *= SQUARE_SIZE

H, _ = cv2.findHomography(corners_sub, objp[:, :2])

with open("config/homography.json", "w") as f:
    json.dump(H.tolist(), f, indent=4)

print("Homografia zapisana jako homography.json")
