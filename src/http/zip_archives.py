import io
import zipfile

import aiohttp
import frontmatter


async def fetch_and_extract_zip(url: str):
    """Download and extract markdown files from a ZIP archive at the given URL.

    Args:
        url (str): The URL of the ZIP archive to download.

    Raises:
        Exception: If the download fails or the file cannot be processed.

    Returns:
        list: A list of dictionaries containing the content and metadata of each markdown file.
    """

    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            if response.status != 200:
                raise Exception(f"Failed to download file: {response.status}")

            data = await response.read()

            repository_data = []

            # Create a ZipFile object from the downloaded content
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for file_info in zf.infolist():
                    filename = file_info.filename.lower()

                    # Only process markdown files
                    if not filename.endswith(".md"):
                        continue

                    # Read and parse each file
                    with zf.open(file_info) as f_in:
                        content = f_in.read()
                        post = frontmatter.loads(content.decode("utf-8"))
                        data = post.to_dict()
                        data["filename"] = filename
                        repository_data.append(data)

            return repository_data
