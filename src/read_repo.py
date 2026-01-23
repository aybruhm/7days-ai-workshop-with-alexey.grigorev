from src.http.zip_archives import fetch_and_extract_zip


async def read_repo_data(repo_owner: str, repo_name: str):
    """
    Download and parse all markdown files from a GitHub repository.

    Args:
        repo_owner: GitHub username or organization
        repo_name: Repository name

    Returns:
        List of dictionaries containing file content and metadata
    """

    url = f"https://codeload.github.com/{repo_owner}/{repo_name}/zip/refs/heads/main"
    data = await fetch_and_extract_zip(url=url)
    return data


if __name__ == "__main__":
    import asyncio

    dtc_data = asyncio.run(read_repo_data("DataTalksClub", "faq"))
    evidently_data = asyncio.run(read_repo_data("evidentlyai", "docs"))

    print(f"Extracted {len(dtc_data)} markdown files from the repository.")
    print(f"Extracted {len(evidently_data)} markdown files from the repository.")
