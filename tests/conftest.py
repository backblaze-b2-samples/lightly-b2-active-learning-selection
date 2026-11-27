def pytest_addoption(parser):
    parser.addoption("--nonce", default=None,
                     help="nonce for the B2 integration test run prefix (default: a fresh one)")
