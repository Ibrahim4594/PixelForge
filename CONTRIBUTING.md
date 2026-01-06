# Contributing to PixelForge

Thank you for your interest in contributing to PixelForge! This document provides guidelines and instructions for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/YOUR_USERNAME/PixelForge.git
   cd PixelForge
   ```

3. Set up the development environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

## Development Guidelines

### Code Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and modular

### File Organization

```
PixelForge/
├── app/           # Gradio web interface
├── scripts/       # Utility scripts
├── tests/         # Unit tests
├── data/          # Training data (not committed)
├── models/        # Model weights (not committed)
└── outputs/       # Generated outputs (not committed)
```

### Adding New Features

1. Create a new branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Write your code with tests

3. Run tests:
   ```bash
   python -m pytest tests/
   ```

4. Submit a pull request

## Types of Contributions

### Bug Fixes
- Check existing issues first
- Create a new issue if needed
- Reference the issue in your PR

### New Features
- Open an issue to discuss the feature first
- Implement with tests
- Update documentation

### Documentation
- Fix typos or unclear explanations
- Add examples
- Improve README

### Training Data
- Share high-quality pixel art datasets
- Ensure proper licensing

## Pull Request Process

1. Update README.md with any new features
2. Add tests for new functionality
3. Ensure all tests pass
4. Update documentation
5. Request review

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Help others learn

## Questions?

Open an issue or reach out to the maintainers.

Thank you for contributing!
