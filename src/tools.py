text_search_tool = {
    "name": "text_search",
    "description": "Search the FAQ database",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query text to look up in the course FAQ.",
            }
        },
        "required": ["query"],
    },
}