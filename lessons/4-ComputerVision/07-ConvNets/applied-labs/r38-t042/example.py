import json


def negotiate(client, server):
    """Return the features available to both peers."""
    return client & server


def invoke(capability, negotiated, dispatch):
    """Dispatch only a negotiated capability."""
    if capability not in negotiated:
        raise ValueError(f"capability was not negotiated: {capability}")
    return dispatch(capability)


if __name__ == "__main__":
    available = negotiate({"tools", "resources"}, {"tools", "prompts"})
    dispatched = []
    invoke("tools", available, dispatched.append)
    try:
        invoke("resources", available, dispatched.append)
    except ValueError as error:
        print(json.dumps({
            "negotiated": sorted(available),
            "dispatched": dispatched,
            "error": str(error),
        }))
