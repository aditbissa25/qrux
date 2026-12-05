"""Vercel serverless entry point: the whole /api/* surface is the Flask app in server.py.

vercel.json rewrites every /api/... request to this function; Flask still sees the
original path, so the routes are identical to `python server.py` locally.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import app  # noqa: E402,F401  (Vercel looks for the WSGI callable `app`)
