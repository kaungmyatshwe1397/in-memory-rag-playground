import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from main import run


class TerminalFlowTests(unittest.TestCase):
    def test_single_key_recovers_from_bad_key_and_model(self):
        calls, output = self.run_flow(
            ["1", "missing", "1", "1", "valid-chat", "1", "valid-embedding"],
            ["rejected-secret", "replacement-secret"],
        )
        self.assertEqual(calls, [
            ("Google GenAI", "rejected-secret", "missing", "chat"),
            ("Google GenAI", "replacement-secret", "missing", "chat"),
            ("Google GenAI", "replacement-secret", "valid-chat", "chat"),
            ("Google GenAI", "replacement-secret", "valid-embedding", "embedding"),
        ])
        self.assertIn("The API key was rejected", output)
        self.assertIn("The provider cannot distinguish", output)

    def test_anthropic_connects_separate_embedding_key(self):
        calls, output = self.run_flow(
            ["3", "valid-chat", "1", "2", "missing", "1", "valid-embedding"],
            ["chat-secret", "embedding-secret"],
        )
        self.assertEqual(calls, [
            ("Anthropic", "chat-secret", "valid-chat", "chat"),
            ("OpenAI", "embedding-secret", "missing", "embedding"),
            ("OpenAI", "embedding-secret", "valid-embedding", "embedding"),
        ])
        self.assertIn("Anthropic's direct API covers chat", output)

    def run_flow(self, answers, keys):
        calls = []
        chat = Mock()
        chat.invoke.return_value = AIMessage(content="Answer from selected chat model")
        embedding = Mock()
        embedding.embed_documents.return_value = [[1.0, 0.0]]
        embedding.embed_query.return_value = [1.0, 0.0]

        def client(connection, model, role):
            key = connection.key.get_secret_value()
            calls.append((connection.provider, key, model, role))
            if key == "rejected-secret" or model == "missing":
                error = Exception(f"Raw provider exception containing {key}")
                error.status_code = 401 if key == "rejected-secret" else 404
                failing = Mock()
                failing.invoke.side_effect = error
                failing.embed_documents.side_effect = error
                return failing
            return chat if role == "chat" else embedding

        with (
            TemporaryDirectory() as directory,
            patch("provider_setup.getpass", side_effect=keys) as key_prompt,
            patch("builtins.input", side_effect=answers),
            patch("provider_setup.make_client", side_effect=client),
            patch("ingestion.document_loader", return_value=[Document(page_content="Indigo is a blue sailboat.")]),
            redirect_stdout(io.StringIO()) as output,
        ):
            path = Path(directory) / "sample.txt"
            path.touch()
            run(path)
            self.assertEqual(key_prompt.call_count, len(keys))

        embedding.embed_documents.assert_called_once_with(["Indigo is a blue sailboat."])
        embedding.embed_query.assert_called_once_with("What is this document about?")
        self.assertIn("Indigo is a blue sailboat.", chat.invoke.call_args.args[0].to_string())
        self.assertIn("Answer from selected chat model", output.getvalue())
        for key in keys:
            self.assertNotIn(key, output.getvalue())
        return calls, output.getvalue()
