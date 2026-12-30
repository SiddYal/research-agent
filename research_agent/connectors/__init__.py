"""Research a user's own documents and data beside the web.

A connector finds items for a query and reads them as plain-text documents (base.py). The
hub (hub.py) picks a user's connected ones, loads their credentials from the encrypted vault
and hands the documents to the search step as ordinary sources, so sanitizing, chunking,
claim extraction and verification work on them unchanged.
"""
