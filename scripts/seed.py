import asyncio
import sys

from nimbusdesk.config import Settings, load_config
from nimbusdesk.db import Database
from nimbusdesk.domain import seed_domain
from nimbusdesk.retrieval import Knowledge, LocalEmbedder


async def main() -> None:
    settings = Settings.from_env()
    db = Database(settings.database_url)
    await db.initialize()
    try:
        if sys.argv[1] == "domain":
            print(await seed_domain(db))
        else:
            config = load_config(settings.config_path)
            print(
                await Knowledge(
                    db,
                    LocalEmbedder(config.embedding_model, config.embedding_revision, settings.embedding_path),
                    config,
                ).seed()
            )
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
