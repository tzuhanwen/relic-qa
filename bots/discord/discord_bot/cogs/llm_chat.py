import os
import logging
from typing import cast

import httpx
from discord.ext import commands
from discord import app_commands, ClientUser, Interaction, Message
from yarl import URL

from .. import channel_registry

logger = logging.getLogger(__name__)


class LLMChat(commands.Cog):

    def __init__(self, bot: commands.Bot, backend_url: str) -> None:
        self.bot = bot
        self.httpx = httpx.AsyncClient()

        self.backend_url = URL(backend_url)
        self.listening_channels = channel_registry.load_channels()

    @app_commands.command(
        name="listen",
        description="listen to everything to this channel without mention the bot",
    )
    async def add_listening_channel(self, interaction: Interaction) -> None:
        channel_id = interaction.channel_id
        if channel_id is None:
            await interaction.response.send_message(
                "Can't get channel info `channel id`"
            )
            return

        channel_registry.add_channel(channel_id)
        # Refresh the listening channels cache
        self.listening_channels = channel_registry.load_channels()

        await interaction.response.send_message(
            "Start listening to all messages on this channel."
        )

    @app_commands.command(
        name="list",
        description="list files processed and archived into backend db",
    )
    async def list_processed_files(self, interaction: Interaction):
        logger.debug("start of list_processed_files")

        res = await self.httpx.post(
            str(self.backend_url / "files" / "list"),
            json=self._make_source_payload(interaction),
            timeout=10,
        )

        await interaction.response.send_message(res.text)

    @commands.Cog.listener()
    async def on_message(self, message: Message):
        author_name = message.author.name
        global_name = message.author.global_name

        if message.author.bot:
            return

        logger.debug(
            f"message from `{global_name} ({author_name})`: `{message.content}`"
        )

        cleaned = self._preprocess_message(message)
        logger.debug(f"{cleaned=}")

        if cleaned is None:
            return

        await self._check_attachments(message)

        if cleaned == "":
            return

        logger.info(f"mentioned in message: {cleaned=}")

        try:
            res = await self.httpx.post(
                str(self.backend_url / "agent"),
                json={"query": cleaned, "source": self._make_source_payload(message)},
            )

            logger.debug(res.text)

            reply = res.json().get("reply")
            if reply is None:
                reply = "no reply from backend"

            await message.reply(reply)

        except Exception as e:
            logger.error("call FastAPI failed")
            await message.reply("fail to send to backend")

        await self.bot.process_commands(message)

    def _preprocess_message(self, message: Message) -> str | None:
        """return None if message doesn't need to send to backend"""

        if self.bot.user is None:
            return None

        mentioned = self.bot.user in message.mentions
        # Refresh listening channels to get latest updates
        self.listening_channels = channel_registry.load_channels()
        in_listening_channels = message.channel.id in self.listening_channels

        if not mentioned and not in_listening_channels:
            return None

        content = message.content

        if self.bot.user in message.mentions:
            bot_user = cast(ClientUser, self.bot.user)
            content = (
                message.content.replace(f"<@{bot_user.id}>", "")
                .replace(f"<@!{bot_user.id}>", "")
                .strip()
            )

        return content

    async def _check_attachments(self, message: Message) -> None:
        if message.attachments:

            payload = {
                "source": self._make_source_payload(message),
                "files": [
                    {
                        "filename": att.filename,
                        "url": att.url,
                        "content_type": att.content_type,
                    }
                    for att in message.attachments
                ],
            }

            await self.httpx.post(
                str(self.backend_url / "files" / "process"),
                json=payload,
                timeout=10,
            )

    @staticmethod
    def _make_source_payload(
        event: Message | Interaction,
    ) -> dict[str, str | int | None]:

        payload: dict[str, str | int | None]
        if isinstance(event, Message):
            payload = {"author_id": event.author.id, "message_id": event.id}
        elif isinstance(event, Interaction):
            payload = {"author_id": event.user.id}
        else:
            raise

        assert event.channel

        payload |= {
            "source_type": "discord",
            "guild_id": event.guild.id if event.guild else None,
            "channel_id": event.channel.id,
        }
        return payload

    async def cog_unload(self):
        logger.info(f"cog `{self.__class__.__name__}` unload")
        await self.httpx.aclose()


async def setup(bot: commands.Bot) -> None:
    logger.debug(f"start setup, {type(bot)=}")

    BACKEND_ENDPOINT = os.getenv("BACKEND_ENDPOINT")
    if BACKEND_ENDPOINT is None:
        raise RuntimeError("env parameters need to be set")

    cog = LLMChat(bot, BACKEND_ENDPOINT)
    await bot.add_cog(cog)
