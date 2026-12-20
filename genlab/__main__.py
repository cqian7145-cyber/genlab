"""Desktop launcher."""
import socket
from threading import Thread
import time
import webbrowser

import uvicorn


def show():
    for _ in range(80):
        try:
            with socket.create_connection(("127.0.0.1", 8765), .25):
                webbrowser.open("http://127.0.0.1:8765/")
                return
        except OSError:
            time.sleep(.25)


if __name__ == "__main__":
    Thread(target=show, daemon=True).start()
    uvicorn.run("genlab.main:api", host="127.0.0.1", port=8765)
