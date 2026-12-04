"""Session credentials, LangChain clients, and terminal setup prompts."""

from dataclasses import dataclass
from getpass import GetPassWarning, getpass
import warnings

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr


EXAMPLES = {
    "Google GenAI": {
        "chat": "gemini-4-hydrogen, gemini-2.5-flash",
        "embedding": "gemini-embedding-001, gemini-embedding-2",
    },
    "OpenAI": {
        "chat": "gpt-4.1-mini, gpt-5-mini",
        "embedding": "text-embedding-3-small, text-embedding-3-large",
    },
    "Anthropic": {"chat": "claude-sonnet-4-6, claude-haiku-4-5"},
    "AWS Bedrock": {
        "chat": "amazon.nova-lite-v1:0, amazon.nova-pro-v1:0",
        "embedding": "amazon.titan-embed-text-v2:0, cohere.embed-english-v3",
    },
}
EMBEDDING_PROVIDERS = [name for name, roles in EXAMPLES.items() if "embedding" in roles]


@dataclass
class Connection:
    provider: str
    key: SecretStr
    region: str | None = None


def choose(label, options):
    """Return a menu option selected by number or exact label."""
    print(label)
    for number, option in enumerate(options, 1):
        print(f"  {number}. {option}")
    while True:
        answer = input("Choice: ").strip()
        for number, option in enumerate(options, 1):
            if answer in (str(number), option):
                return option
        print("Choose a listed option.")


def required(prompt):
    """Read a nonempty value from the terminal."""
    while not (value := input(prompt).strip()):
        print("Enter a value.")
    return value


def read_key(provider):
    """Read a nonempty API key without echoing it and wrap it as a secret."""
    while True:
        with warnings.catch_warnings():
            # Refuse getpass's fallback to visible input.
            warnings.simplefilter("error", GetPassWarning)
            key = getpass(f"{provider} API key (hidden): ").strip()
        if key:
            return SecretStr(key)
        print("Enter an API key.")


def connect(provider):
    """Collect the provider's session key and its AWS region when required."""
    key = read_key(provider)
    region = required("AWS region: ") if provider == "AWS Bedrock" else None
    return Connection(provider, key, region)


def make_client(connection, model, role):
    """Build a LangChain client for the selected role using session credentials."""
    key = connection.key
    chat = role == "chat"
    if connection.provider == "Google GenAI":
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

        integration = ChatGoogleGenerativeAI if chat else GoogleGenerativeAIEmbeddings
        return integration(model=model, google_api_key=key, vertexai=False, max_retries=0)
    if connection.provider == "OpenAI":
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        integration = ChatOpenAI if chat else OpenAIEmbeddings
        return integration(model=model, api_key=key, max_retries=0)
    if connection.provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, api_key=key, max_tokens=512, max_retries=0)

    from botocore.config import Config
    from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
    from langchain_aws.utils import create_aws_client

    # Bind the bearer key to this client so separate sessions can use separate keys.
    client = create_aws_client(
        "bedrock-runtime", region_name=connection.region, api_key=key,
        config=Config(retries={"total_max_attempts": 1}),
    )
    integration = ChatBedrockConverse if chat else BedrockEmbeddings
    return integration(model_id=model, client=client, region_name=connection.region)


def describe_error(error):
    """Return a safe explanation and suggested correction from provider errors."""
    status = None
    codes = set()
    messages = []
    # LangChain can wrap SDK exceptions, so inspect the original provider response too.
    while error is not None:
        response = getattr(error, "response", None)
        status = getattr(error, "status_code", None) or getattr(response, "status_code", None) or status
        for body in (getattr(error, "body", None), getattr(error, "details", None), response):
            if not isinstance(body, dict):
                continue
            detail = body.get("error", body.get("Error", body))
            if not isinstance(detail, dict):
                continue
            status = body.get("ResponseMetadata", {}).get("HTTPStatusCode", status)
            codes.update(str(detail.get(field, "")).lower() for field in ("Code", "code", "type", "status"))
            codes.update(
                str(item.get("reason", "")).lower()
                for item in detail.get("details", []) if isinstance(item, dict)
            )
            messages.append(str(detail.get("message", detail.get("Message", ""))).lower())
        code = getattr(error, "code", None)
        if isinstance(code, int):
            status = code
        elif isinstance(code, str):
            codes.add(code.lower())
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)

    message = " ".join(messages)
    if status == 401 or codes & {
        "api_key_invalid", "api_key_expired", "invalid_api_key", "authentication_error",
        "unauthenticated", "unrecognizedclientexception", "expiredtokenexception",
        "invalidclienttokenid", "invalidsignatureexception", "incompletesignature",
    } or any(phrase in message for phrase in (
        "api key not valid", "invalid api key", "invalid bearer token",
        "security token included in the request is invalid",
    )):
        return "The API key was rejected or has expired.", "key"

    if any(phrase in message for phrase in (
        "not a chat model", "not an embedding model", "does not support embeddings",
        "does not support chat", "not supported in the v1/chat/completions endpoint",
        "doesn't support this api", "does not support the converse api",
        "not supported for embedcontent", "not supported for generatecontent",
        "not supported for embedding",
    )) and "not found" not in message:
        return "The provider says this model cannot perform the selected role.", "model"

    if (
        "does not exist or" in message
        or "not found or" in message
        or ("not found" in message and "not supported" in message)
    ):
        return "The provider cannot distinguish an unknown model ID from restricted access or endpoint support.", "model"

    if any(phrase in message for phrase in (
        "invalid model identifier", "unknown model", "model identifier is invalid",
        "invalid model id", "no such model",
    )):
        return "The provider reports an unknown or invalid model ID.", "model"

    if any(phrase in message for phrase in (
        "access to the model", "access to this model", "access to model",
        "access to the specified model", "access to the requested model",
        "model access", "permission to access this model",
    )):
        return "The provider says this account lacks access to the model.", "model"

    # A bare not-found response can also hide a model the caller cannot access.
    if status == 404 or codes & {"model_not_found", "resourcenotfoundexception", "not_found"}:
        return "The provider cannot distinguish an unknown model ID from restricted access.", "model"

    if status == 403 or codes & {"permission_denied", "permission_error", "accessdeniedexception"}:
        return "The provider denied the request. Check key permissions and model access.", "key"
    if status == 429:
        return "The provider reported a rate or quota limit.", None
    return "The request failed. Check the model ID, credentials, region, and provider availability.", None


class ModelFailure(Exception):
    def __init__(self, connection, model, role, error):
        """Record the failed role and build a message safe to display."""
        self.role = role
        explanation, self.correction = describe_error(error)
        safe_model = model.replace(connection.key.get_secret_value(), "[redacted]")
        super().__init__(f"{connection.provider} / {safe_model} / {role} failed. {explanation}")


@dataclass
class Selection:
    connection: Connection
    role: str
    model: str

    def call(self, fn, *args):
        """Run a provider operation and wrap failures with the selected model and role."""
        try:
            return fn(*args)
        except Exception as error:
            raise ModelFailure(self.connection, self.model, self.role, error) from None

    def client(self):
        """Construct the selected client using the current key and model ID."""
        return self.call(make_client, self.connection, self.model, self.role)

    def recover(self, error):
        """Offer corrections for the failed role or end the session."""
        print(error)
        options = ["Enter another API key", "Enter another model ID", "Retry", "Quit"]
        if error.correction == "model":
            options[0], options[1] = options[1], options[0]
        action = choose("How would you like to continue?", options)
        if action == "Quit":
            raise EOFError
        if action == "Enter another API key":
            self.connection.key = read_key(self.connection.provider)
        if action == "Enter another model ID":
            self.model = model_id(self.connection.provider, self.role)


class SessionEmbeddings(Embeddings):
    def __init__(self, selection, client):
        """Keep the embedding client and its selection together for error reporting."""
        self.selection = selection
        self.client = client

    def embed_documents(self, texts):
        """Embed document chunks and identify failures as embedding errors."""
        return self.selection.call(self.client.embed_documents, texts)

    def embed_query(self, text):
        """Embed the search query with the same client used for documents."""
        return self.selection.call(self.client.embed_query, text)


def model_id(provider, role):
    """Show examples and read the model ID entered by the user."""
    print(f"{provider} {role} model examples: {EXAMPLES[provider][role]}")
    return required(f"Enter the {role} model ID: ")


def prepare_chat(selection):
    """Test the chat selection and return a runnable with the same error handling."""
    while True:
        try:
            client = selection.client()
            selection.call(client.invoke, "Reply with OK.")
            return RunnableLambda(lambda prompt: selection.call(client.invoke, prompt))
        except ModelFailure as error:
            selection.recover(error)
