def pytest_addoption(parser):
    parser.addoption("--nonce", default=None,
                     help="nonce for the B2 integration test run prefix (default: a fresh one)")
    parser.addoption("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"),
                     help="device for the B2 integration test's training and embedding")
