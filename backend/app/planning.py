# Share of the recommended quantity cooked in each stage.
INITIAL_SHARE = 0.70
RESERVE_SHARE = 0.20
# The rapid batch is whatever is left (about 10%), so the total always matches.


def build_batch_plan(recommended_quantity: int) -> dict:
    initial = int(recommended_quantity * INITIAL_SHARE)
    reserve = int(recommended_quantity * RESERVE_SHARE)
    rapid = recommended_quantity - initial - reserve
    return {
        "total": recommended_quantity,
        "initial_batch": initial,
        "reserve_batch": reserve,
        "rapid_batch": rapid,
    }
