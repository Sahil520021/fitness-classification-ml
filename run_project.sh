#!/bin/bash

# Fitness Classification Project Runner
# This script sets up the environment and runs the project

echo "🚀 Setting up Fitness Classification Project Environment..."

# Set OpenMP environment variables for XGBoost
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"

echo "✅ Environment variables set"
echo "   LDFLAGS: $LDFLAGS"
echo "   CPPFLAGS: $CPPFLAGS"

# Function to show usage
show_usage() {
    echo ""
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  train     - Train the model"
    echo "  evaluate  - Evaluate the trained model"
    echo "  api       - Start the FastAPI server"
    echo "  test      - Test project imports"
    echo "  help      - Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 train"
    echo "  $0 evaluate"
    echo "  $0 api"
    echo ""
}

# Function to test imports
test_imports() {
    echo "🧪 Testing project imports..."
    python -c "
try:
    import src.config
    import src.data
    import src.preprocess
    import src.modeling
    import src.train
    import src.evaluate
    import src.infer
    import src.utils
    print('✅ All modules imported successfully!')
except Exception as e:
    print(f'❌ Import error: {e}')
    exit(1)
"
}

# Function to train model
train_model() {
    echo "🏋️ Training model..."
    if [ ! -f "fitness_dataset.csv" ]; then
        echo "❌ Error: fitness_dataset.csv not found in current directory"
        echo "   Please ensure the dataset file is present"
        exit 1
    fi
    
    python -m src.train --data_path fitness_dataset.csv --out_dir artifacts/
}

# Function to evaluate model
evaluate_model() {
    echo "📊 Evaluating model..."
    if [ ! -d "artifacts" ]; then
        echo "❌ Error: artifacts directory not found"
        echo "   Please train the model first using: $0 train"
        exit 1
    fi
    
    python -m src.evaluate --data_path fitness_dataset.csv --artifacts_dir artifacts/
}

# Function to start API
start_api() {
    echo "🌐 Starting FastAPI server..."
    if [ ! -d "artifacts" ]; then
        echo "❌ Error: artifacts directory not found"
        echo "   Please train the model first using: $0 train"
        exit 1
    fi
    
    echo "🚀 Starting server at http://localhost:8000"
    echo "📖 API documentation available at http://localhost:8000/docs"
    echo "⏹️  Press Ctrl+C to stop the server"
    echo ""
    
    uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
}

# Main script logic
case "${1:-help}" in
    "train")
        train_model
        ;;
    "evaluate")
        evaluate_model
        ;;
    "api")
        start_api
        ;;
    "test")
        test_imports
        ;;
    "help"|*)
        show_usage
        ;;
esac
