"""Sample training data copied from the Annam AI v1 Streamlit app.

This is hand-typed SAMPLE DATA (21 rows), not real kitchen records.
It will be replaced by logged data from the database in a later step.
"""

DATA_SOURCE_LABEL = "sample data"

FEATURES = ["attendance", "previous_consumption", "event"]
TARGET = "meals_required"

SAMPLE_DATA = {
    "attendance": [
        200, 250, 300, 350, 400, 450, 500,
        220, 280, 320, 380, 420, 470, 520,
        240, 290, 340, 390, 430, 480, 550,
    ],
    "previous_consumption": [
        180, 230, 280, 330, 380, 420, 470,
        200, 260, 300, 360, 400, 450, 490,
        220, 270, 320, 370, 410, 460, 520,
    ],
    "event": [
        0, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 0, 1, 0, 1,
        0, 0, 1, 0, 1, 0, 1,
    ],
    "meals_required": [
        190, 240, 295, 340, 390, 440, 495,
        210, 270, 315, 370, 410, 460, 510,
        230, 280, 335, 380, 420, 470, 540,
    ],
}
