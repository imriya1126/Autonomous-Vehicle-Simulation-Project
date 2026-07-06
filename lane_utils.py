import cv2
import numpy as np


def region_of_interest(edges):
    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (width, height),
        (width // 2, int(height * 0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


def average_slope_intercept(frame, lines):

    left_fit = []
    right_fit = []

    if lines is None:
        return []

    for line in lines:

        x1, y1, x2, y2 = line.reshape(4)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        if slope < -0.3:
            left_fit.append((slope, intercept))

        elif slope > 0.3:
            right_fit.append((slope, intercept))

    lane_lines = []

    if left_fit:
        lane_lines.append(make_points(frame, np.average(left_fit, axis=0)))

    if right_fit:
        lane_lines.append(make_points(frame, np.average(right_fit, axis=0)))

    return lane_lines


def make_points(frame, line):

    height, width, _ = frame.shape

    slope, intercept = line

    y1 = height
    y2 = int(height * 0.6)

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return [[x1, y1, x2, y2]]


def draw_lane_lines(frame, lane_lines):

    line_image = np.zeros_like(frame)

    for line in lane_lines:

        x1, y1, x2, y2 = line[0]

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            8
        )

    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)