import flower_classifier.state as state

def get_active_model():
    return state.active_model

def load_model(which_model: str) -> str:
    # find model in folder

    # if model not found, return

    # delete current model, run GC to free up memory

    # instantiate that model into memory

    # set state.active_model

    return state.active_model