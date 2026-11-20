"""SQLite persistence layer for pothole detection events.

Import connection and repository functions from their dedicated modules. The
package intentionally avoids eager imports so database utilities can be used
by FastAPI workers without initializing Streamlit components.
"""
