# hyperparameter_tuning.py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import itertools
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

class ModelTuner:
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.best_model = None
        self.best_params = {}
        self.best_accuracy = 0
        self.results = []
    
    def create_model(self, units=32, dropout=0.3, learning_rate=0.001):
        """LSTM মডেল বিল্ড"""
        model = keras.Sequential([
            layers.Input(shape=(self.X_train.shape[1], 3)),
            layers.LSTM(units, return_sequences=True),
            layers.Dropout(dropout),
            layers.LSTM(units//2, return_sequences=False),
            layers.Dropout(dropout),
            layers.Dense(16, activation='relu'),
            layers.Dense(3, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def grid_search(self, param_grid, epochs=20):
        """Grid Search চালানো"""
        print("🔍 Starting Hyperparameter Tuning...")
        print("="*60)
        
        # সব কম্বিনেশন জেনারেট
        keys = param_grid.keys()
        values = param_grid.values()
        combinations = list(itertools.product(*values))
        
        print(f"📊 Total combinations to try: {len(combinations)}")
        
        for i, combo in enumerate(combinations):
            params = dict(zip(keys, combo))
            print(f"\n🔧 Trial {i+1}/{len(combinations)}: {params}")
            
            # মডেল বিল্ড
            model = self.create_model(
                units=params['units'],
                dropout=params['dropout'],
                learning_rate=params.get('learning_rate', 0.001)
            )
            
            # ট্রেন
            history = model.fit(
                self.X_train, self.y_train,
                epochs=epochs,
                batch_size=params.get('batch_size', 8),
                validation_data=(self.X_test, self.y_test),
                verbose=0
            )
            
            # ইভালুয়েট
            val_acc = max(history.history['val_accuracy'])
            train_acc = max(history.history['accuracy'])
            
            print(f"   ✅ Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
            
            # রেজাল্ট সংরক্ষণ
            result = params.copy()
            result['train_accuracy'] = train_acc
            result['val_accuracy'] = val_acc
            self.results.append(result)
            
            # বেস্ট মডেল আপডেট
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self.best_params = params
                self.best_model = model
                print(f"   🏆 New best model found!")
        
        return self.best_params, self.best_accuracy
    
    def plot_results(self):
        """টিউনিং রেজাল্ট ভিজুয়ালাইজ"""
        df = pd.DataFrame(self.results)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Units vs Accuracy
        if 'units' in df.columns:
            for units in df['units'].unique():
                subset = df[df['units'] == units]
                axes[0,0].plot(subset.index, subset['val_accuracy'], 'o-', label=f'Units={units}')
            axes[0,0].set_xlabel('Trial')
            axes[0,0].set_ylabel('Validation Accuracy')
            axes[0,0].set_title('Units vs Accuracy')
            axes[0,0].legend()
            axes[0,0].grid(True)
        
        # 2. Dropout vs Accuracy
        if 'dropout' in df.columns:
            for dropout in df['dropout'].unique():
                subset = df[df['dropout'] == dropout]
                axes[0,1].plot(subset.index, subset['val_accuracy'], 'o-', label=f'Dropout={dropout}')
            axes[0,1].set_xlabel('Trial')
            axes[0,1].set_ylabel('Validation Accuracy')
            axes[0,1].set_title('Dropout vs Accuracy')
            axes[0,1].legend()
            axes[0,1].grid(True)
        
        # 3. Heatmap of best params
        try:
            pivot = df.pivot_table(
                values='val_accuracy', 
                index='units', 
                columns='dropout',
                aggfunc='mean'
            )
            sns.heatmap(pivot, annot=True, fmt='.3f', ax=axes[1,0], cmap='YlOrRd')
            axes[1,0].set_title('Average Accuracy by Units & Dropout')
        except:
            axes[1,0].text(0.5, 0.5, 'Insufficient data for heatmap', ha='center')
        
        # 4. Best model performance
        axes[1,1].bar(['Train', 'Validation'], 
                      [df['train_accuracy'].max(), df['val_accuracy'].max()],
                      color=['blue', 'green'])
        axes[1,1].set_ylim([0, 1])
        axes[1,1].set_ylabel('Accuracy')
        axes[1,1].set_title('Best Model Performance')
        axes[1,1].grid(True, alpha=0.3)
        
        for i, v in enumerate([df['train_accuracy'].max(), df['val_accuracy'].max()]):
            axes[1,1].text(i, v + 0.02, f'{v:.3f}', ha='center')
        
        plt.tight_layout()
        return fig
    
    def save_results(self, filename='tuning_results.csv'):
        """রেজাল্ট সেভ"""
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False)
        print(f"✅ Results saved to {filename}")
        
        # বেস্ট প্যারামিটার প্রিন্ট
        print("\n🏆 BEST PARAMETERS:")
        for key, value in self.best_params.items():
            print(f"   {key}: {value}")
        print(f"   best_val_accuracy: {self.best_accuracy:.4f}")
        
        return df

# টেস্ট করার জন্য সিম্পল উদাহরণ
if __name__ == "__main__":
    print("🔧 Hyperparameter Tuning Module Loaded Successfully!")
    print("\n📝 How to use:")
    print("""
    from hyperparameter_tuning import ModelTuner
    
    # আপনার ট্রেনড ডেটা দিয়ে
    tuner = ModelTuner(X_train, y_train, X_test, y_test)
    
    # প্যারামিটার গ্রিড ডিফাইন
    param_grid = {
        'units': [16, 32, 48],
        'dropout': [0.2, 0.3, 0.4],
        'batch_size': [4, 8],
        'learning_rate': [0.1, 0.01, 0.001]
    }
    
    # টিউনিং চালান
    best_params, best_acc = tuner.grid_search(param_grid, epochs=15)
    
    # রেজাল্ট দেখুন
    tuner.plot_results()
    plt.show()
    """)