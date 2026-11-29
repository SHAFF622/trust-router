"""
The research workspace: a question in, a plan of our fixed tools, each tool
call run as a live step, a notebook of the agent's reasoning, and a run log
written by code alone, hash-chained so a later edit shows.

  env      keys from .env.local (names only, never values)
  store    session files under data/sessions/ (atomic, locked)
  runlog   the hash-chained log and its check
  tools    the fixed tool menu
  agent    the planner and the loop that runs a turn
"""
