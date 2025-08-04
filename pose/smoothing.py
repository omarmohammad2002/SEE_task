class EMASmoother:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.prev = None

    def smooth(self, keypoints):
        if self.prev is None:
            self.prev = keypoints
            return keypoints
        smoothed = [
            [self.alpha * x + (1 - self.alpha) * px for x, px in zip(curr, prev)]
            for curr, prev in zip(keypoints, self.prev)
        ]
        self.prev = smoothed
        return smoothed
