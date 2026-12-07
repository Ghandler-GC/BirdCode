#!/bin/sh
# Uses the project's preferred test runner.
exec python3 -m nose2 -v -s tests
