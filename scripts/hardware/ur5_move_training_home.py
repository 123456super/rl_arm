#!/usr/bin/env python3
"""Fixed training-home move; --execute requires prior on-site authorization."""
from ur5_move_j1 import main

if __name__ == '__main__':
    main(training_home=True)
