"""Start Orekit in the main thread, then run the orbit explorer with Streamlit.

Use this instead of ``streamlit run``:

    python webapp/run.py [streamlit options]

Streamlit runs each session's script in a worker thread. If the first Orekit
call happens there, the JVM starts in that thread, which then keeps the
process from exiting: the server hangs on Ctrl+C. Starting Orekit here, in
the main thread, avoids that; worker threads then attach to the JVM as
daemon threads.
"""

import sys
from pathlib import Path

from streamlit.web import cli

import tellurion as tell

if __name__ == "__main__":
    tell.init_orekit()
    app = Path(__file__).with_name("orbit_explorer.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    sys.exit(cli.main())
