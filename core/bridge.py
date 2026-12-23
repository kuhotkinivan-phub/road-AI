from core.api import RoadAI


class Bridge:

    def __init__(self):
        self.road_ai = RoadAI()

    def analyze(self, latitude, longitude, bounds=None):
        try:
            return self.road_ai.analyze(
                latitude,
                longitude,
                bounds
            )

        except ValueError as error:
            raise Exception(str(error))
