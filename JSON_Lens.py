import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np
from collections import Counter
import re

# Set style for better looking charts
plt.style.use('default')
sns.set_palette("husl")


class JSONAnalyzerAI:
    """
    AI-powered JSON analyzer with flexible path handling and intelligent insights
    """

    def __init__(self):
        self.analysis_results = []

    def detect_anomalies_statistical(self, numeric_data):
        """Statistical anomaly detection without sklearn"""
        anomalies = {}

        for field_path, values in numeric_data.items():
            if len(values) > 5:  # Need sufficient data
                try:
                    values_array = np.array(values)
                    mean = np.mean(values_array)
                    std = np.std(values_array)

                    # Detect outliers (beyond 2 standard deviations)
                    outliers = []
                    for i, value in enumerate(values):
                        if abs(value - mean) > 2 * std:
                            outliers.append((i, value))

                    if outliers:
                        anomalies[field_path] = {
                            'anomalous_values': [val for _, val in outliers],
                            'indices': [idx for idx, _ in outliers],
                            'normal_range': [mean - std, mean + std],
                            'mean': mean,
                            'std': std
                        }
                except Exception as e:
                    continue

        return anomalies

    def analyze_json_structure(self, data, current_path="", depth=0):
        """Recursively analyze JSON structure and extract metadata"""
        if depth > 10:  # Prevent infinite recursion
            return {}

        structure_info = {
            'path': current_path,
            'type': type(data).__name__,
            'depth': depth
        }

        if isinstance(data, dict):
            structure_info['keys'] = list(data.keys())
            structure_info['key_count'] = len(data.keys())
            structure_info['children'] = []

            for key, value in data.items():
                new_path = f"{current_path}.{key}" if current_path else key
                child_info = self.analyze_json_structure(
                    value, new_path, depth + 1)
                structure_info['children'].append(child_info)

        elif isinstance(data, list):
            structure_info['length'] = len(data)
            structure_info['children'] = []

            # Analyze first few elements to understand list structure
            sample_size = min(3, len(data))
            for i in range(sample_size):
                child_info = self.analyze_json_structure(
                    data[i], f"{current_path}[{i}]", depth + 1
                )
                structure_info['children'].append(child_info)

        elif isinstance(data, (int, float)):
            structure_info['numeric_value'] = data
            structure_info['detected_type'] = 'numeric'

        elif isinstance(data, str):
            structure_info['string_value'] = data
            structure_info['length'] = len(data)

            # Detect data types
            if self._is_timestamp(data):
                structure_info['detected_type'] = 'timestamp'
            elif self._is_identifier(data):
                structure_info['detected_type'] = 'identifier'
            elif self._is_numeric_string(data):
                structure_info['detected_type'] = 'numeric_string'
            else:
                structure_info['detected_type'] = 'text'

        elif isinstance(data, bool):
            structure_info['detected_type'] = 'boolean'
            structure_info['value'] = data

        return structure_info

    def _is_timestamp(self, value):
        """Check if string appears to be a timestamp"""
        timestamp_patterns = [
            r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}',
            r'\d{2}/\d{2}/\d{4}',
            r'\d{4}-\d{2}-\d{2}',
            r'\d{2}:\d{2}:\d{2}'
        ]
        return any(re.search(pattern, value) for pattern in timestamp_patterns)

    def _is_identifier(self, value):
        """Check if string appears to be an identifier"""
        id_indicators = ['id', 'key', 'code', 'number', 'ref', 'uuid']
        return any(indicator in value.lower() for indicator in id_indicators)

    def _is_numeric_string(self, value):
        """Check if string can be converted to numeric"""
        try:
            float(value)
            return True
        except ValueError:
            return False

    def extract_all_data(self, data, current_path="", extracted_data=None):
        """Extract all data with paths for comprehensive analysis"""
        if extracted_data is None:
            extracted_data = {
                'numeric': {},
                'string': {},
                'boolean': {},
                'timestamps': {},
                'identifiers': {}
            }

        if isinstance(data, dict):
            for key, value in data.items():
                new_path = f"{current_path}.{key}" if current_path else key
                self.extract_all_data(value, new_path, extracted_data)

        elif isinstance(data, list):
            for i, item in enumerate(data):
                new_path = f"{current_path}[{i}]"
                self.extract_all_data(item, new_path, extracted_data)

        elif isinstance(data, (int, float)):
            if current_path not in extracted_data['numeric']:
                extracted_data['numeric'][current_path] = []
            extracted_data['numeric'][current_path].append(data)

        elif isinstance(data, str):
            if current_path not in extracted_data['string']:
                extracted_data['string'][current_path] = []
            extracted_data['string'][current_path].append(data)

            # Categorize strings
            if self._is_timestamp(data):
                if current_path not in extracted_data['timestamps']:
                    extracted_data['timestamps'][current_path] = []
                extracted_data['timestamps'][current_path].append(data)
            elif self._is_identifier(data):
                if current_path not in extracted_data['identifiers']:
                    extracted_data['identifiers'][current_path] = []
                extracted_data['identifiers'][current_path].append(data)

        elif isinstance(data, bool):
            if current_path not in extracted_data['boolean']:
                extracted_data['boolean'][current_path] = []
            extracted_data['boolean'][current_path].append(data)

        return extracted_data

    def generate_ai_insights(self, structure_info, extracted_data):
        """Generate AI-powered insights about the JSON data"""
        insights = []

        # Structure insights
        total_keys = self._count_total_keys(structure_info)
        max_depth = self._get_max_depth(structure_info)

        insights.append(
            f"Structure Analysis: {total_keys} total fields, {max_depth} levels deep")

        # Data type distribution
        numeric_fields = len(extracted_data['numeric'])
        string_fields = len(extracted_data['string'])
        timestamp_fields = len(extracted_data['timestamps'])
        identifier_fields = len(extracted_data['identifiers'])

        insights.append(
            f"Data Composition: {numeric_fields} numeric, {string_fields} text, {timestamp_fields} timestamp, {identifier_fields} identifier fields")

        # Key patterns detection
        key_patterns = self._detect_key_patterns(structure_info)
        if key_patterns:
            insights.append(f"Key Patterns: {', '.join(key_patterns[:3])}")

        # Data quality assessment
        quality_score = self._assess_data_quality(extracted_data)
        if quality_score > 0.8:
            insights.append(
                "Data Quality: Excellent - rich and well-structured data")
        elif quality_score > 0.6:
            insights.append(
                "Data Quality: Good - some opportunities for enhancement")
        else:
            insights.append(
                "Data Quality: Basic - consider adding more structured data")

        # Statistical insights for numeric data
        if extracted_data['numeric']:
            numeric_insights = self._analyze_numeric_data(
                extracted_data['numeric'])
            insights.extend(numeric_insights)

        # Temporal insights
        if extracted_data['timestamps']:
            temporal_insights = self._analyze_temporal_data(
                extracted_data['timestamps'])
            insights.extend(temporal_insights)

        # Business domain detection
        domain = self._detect_business_domain(structure_info, extracted_data)
        if domain:
            insights.append(f"Domain Detection: Appears to be {domain} data")

        return insights

    def _count_total_keys(self, structure_info):
        """Count total number of keys in structure"""
        count = structure_info.get('key_count', 0)
        if 'children' in structure_info:
            for child in structure_info['children']:
                count += self._count_total_keys(child)
        return count

    def _get_max_depth(self, structure_info):
        """Calculate maximum depth of JSON structure"""
        max_depth = structure_info.get('depth', 0)
        if 'children' in structure_info:
            for child in structure_info['children']:
                child_depth = self._get_max_depth(child)
                max_depth = max(max_depth, child_depth)
        return max_depth

    def _detect_key_patterns(self, structure_info):
        """Detect common key patterns in the data"""
        patterns = []
        all_keys = self._extract_all_keys(structure_info)

        # Common pattern detection
        if any('timestamp' in key.lower() for key in all_keys):
            patterns.append("timestamps")
        if any('id' in key.lower() for key in all_keys):
            patterns.append("identifiers")
        if any('name' in key.lower() for key in all_keys):
            patterns.append("naming conventions")
        if any('date' in key.lower() for key in all_keys):
            patterns.append("date fields")
        if any('address' in key.lower() for key in all_keys):
            patterns.append("location data")

        return patterns

    def _extract_all_keys(self, structure_info, keys=None):
        """Extract all keys from the structure"""
        if keys is None:
            keys = []

        if 'keys' in structure_info:
            keys.extend(structure_info['keys'])

        if 'children' in structure_info:
            for child in structure_info['children']:
                self._extract_all_keys(child, keys)

        return keys

    def _assess_data_quality(self, extracted_data):
        """Assess overall data quality score"""
        score = 0.0
        total_components = 0

        # Numeric data presence
        if extracted_data['numeric']:
            score += 0.3
        total_components += 1

        # Structured identifiers
        if extracted_data['identifiers']:
            score += 0.2
        total_components += 1

        # Temporal data
        if extracted_data['timestamps']:
            score += 0.2
        total_components += 1

        # Data variety
        field_types = sum(
            1 for data_type in extracted_data.values() if data_type)
        score += (field_types / len(extracted_data)) * 0.3

        return score / total_components if total_components > 0 else 0

    def _analyze_numeric_data(self, numeric_data):
        """Generate insights about numeric data"""
        insights = []

        # Analyze first 5
        for field_path, values in list(numeric_data.items())[:5]:
            if len(values) > 1:
                stats = {
                    'min': np.min(values),
                    'max': np.max(values),
                    'mean': np.mean(values),
                    'std': np.std(values)
                }

                field_name = field_path.split(
                    '.')[-1] if '.' in field_path else field_path

                # Format the insight based on value magnitude
                if stats['max'] > 1000000:
                    insight = f"{field_name}: range {stats['min']/1000000:.2f}M-{stats['max']/1000000:.2f}M, avg {stats['mean']/1000000:.2f}M"
                elif stats['max'] > 1000:
                    insight = f"{field_name}: range {stats['min']/1000:.2f}K-{stats['max']/1000:.2f}K, avg {stats['mean']/1000:.2f}K"
                else:
                    insight = f"{field_name}: range {stats['min']:.2f}-{stats['max']:.2f}, avg {stats['mean']:.2f}"

                # Detect if values are categorical
                unique_ratio = len(set(values)) / len(values)
                if unique_ratio < 0.3:
                    insight += " (appears categorical)"

                insights.append(insight)

        return insights[:3]  # Return top 3 insights

    def _analyze_temporal_data(self, temporal_data):
        """Generate insights about temporal data"""
        insights = []

        if temporal_data:
            insights.append(
                "Temporal Data: Timestamps detected - suitable for time series analysis")

        return insights

    def _detect_business_domain(self, structure_info, extracted_data):
        """Detect potential business domain based on data patterns"""
        all_keys = self._extract_all_keys(structure_info)
        key_text = ' '.join(all_keys).lower()

        domain_indicators = {
            'ecommerce': ['price', 'product', 'order', 'cart', 'inventory'],
            'finance': ['amount', 'transaction', 'balance', 'currency', 'payment'],
            'healthcare': ['patient', 'medical', 'diagnosis', 'treatment', 'hospital'],
            'iot': ['sensor', 'reading', 'device', 'measurement', 'timestamp'],
            'social': ['user', 'post', 'comment', 'like', 'follower'],
            'analytics': ['metric', 'statistic', 'measurement', 'kpi', 'performance']
        }

        for domain, indicators in domain_indicators.items():
            if any(indicator in key_text for indicator in indicators):
                return domain

        return None


def find_json_files(path):
    """
    Find JSON files - handles both individual files and directories
    Returns list of JSON file paths
    """
    json_files = []

    if os.path.isfile(path):
        # Single file provided
        if path.lower().endswith('.json'):
            json_files.append(path)
            print(f"Single JSON file detected: {os.path.basename(path)}")
        else:
            print(f"Error: {path} is not a JSON file")
            return []

    elif os.path.isdir(path):
        # Directory provided - search recursively
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith('.json'):
                    full_path = os.path.join(root, file)
                    json_files.append(full_path)

        # Sort by file size (largest first)
        json_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
        print(f"Directory detected: Found {len(json_files)} JSON files")

    else:
        print(f"Error: Path does not exist - {path}")
        return []

    return json_files


def get_user_input():
    """
    Get path from user input with validation
    Handles both files and directories
    """
    while True:
        print("\nPlease enter the path to a JSON file OR folder containing JSON files:")
        print("NOTE: If you copy the path from file explorer, remove the quotes around it")
        print("Examples:")
        print("  - Single file: C:/Users/Name/Documents/data.json")
        print("  - Folder: C:/Users/Name/Documents/JSONFiles")
        print("Or press Enter to skip and exit the program.")

        path = input("Path: ").strip()

        # Check if user wants to exit
        if not path:
            print("No path provided. Exiting program.")
            return None

        # Remove quotes if user pastes a path with quotes
        path = path.strip('"').strip("'")

        if not path:
            print("Please enter a valid path or press Enter to exit.")
            continue

        if not os.path.exists(path):
            print("Path does not exist. Please check the path and try again.")
            continue

        return path


def analyze_single_json_file(file_path):
    """
    Analyze a single JSON file in detail
    """
    print(f"\nAnalyzing single file: {os.path.basename(file_path)}")

    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)

        # Initialize AI analyzer
        ai_analyzer = JSONAnalyzerAI()

        # Analyze structure
        structure_info = ai_analyzer.analyze_json_structure(data)

        # Extract all data
        extracted_data = ai_analyzer.extract_all_data(data)

        # Detect anomalies
        anomalies = ai_analyzer.detect_anomalies_statistical(
            extracted_data['numeric'])

        # Generate AI insights
        insights = ai_analyzer.generate_ai_insights(
            structure_info, extracted_data)

        # Print detailed analysis
        print("\n" + "=" * 60)
        print("DETAILED JSON ANALYSIS")
        print("=" * 60)

        print(f"\nFile: {os.path.basename(file_path)}")
        print(f"Size: {os.path.getsize(file_path) / 1024:.1f} KB")
        print(f"Location: {file_path}")

        print(f"\nSTRUCTURE OVERVIEW:")
        print(
            f"- Total fields: {ai_analyzer._count_total_keys(structure_info)}")
        print(f"- Maximum depth: {ai_analyzer._get_max_depth(structure_info)}")
        print(f"- Root type: {structure_info.get('type', 'Unknown')}")

        if 'keys' in structure_info:
            print(
                f"- Root keys: {', '.join(structure_info['keys'][:10])}{'...' if len(structure_info['keys']) > 10 else ''}")

        print(f"\nDATA COMPOSITION:")
        print(f"- Numeric fields: {len(extracted_data['numeric'])}")
        print(f"- Text fields: {len(extracted_data['string'])}")
        print(f"- Timestamp fields: {len(extracted_data['timestamps'])}")
        print(f"- Identifier fields: {len(extracted_data['identifiers'])}")
        print(f"- Boolean fields: {len(extracted_data['boolean'])}")

        print(f"\nAI INSIGHTS:")
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")

        if anomalies:
            print(f"\nANOMALIES DETECTED ({len(anomalies)} fields):")
            for field_path, anomaly_info in anomalies.items():
                print(
                    f"- {field_path}: {len(anomaly_info['anomalous_values'])} unusual values")

        # Show sample of main data sections
        print(f"\nTOP-LEVEL STRUCTURE:")
        if isinstance(data, dict) and data:
            for key, value in list(data.items())[:5]:
                value_type = type(value).__name__
                if isinstance(value, (list, dict)):
                    value_desc = f"{value_type} with {len(value)} items"
                else:
                    value_desc = f"{value_type}: {str(value)[:50]}{'...' if len(str(value)) > 50 else ''}"
                print(f"- {key}: {value_desc}")

        return {
            'file_path': file_path,
            'file_name': os.path.basename(file_path),
            'file_size_kb': os.path.getsize(file_path) / 1024,
            'structure_info': structure_info,
            'extracted_data': extracted_data,
            'anomalies': anomalies,
            'insights': insights,
            'data_sample': data
        }

    except Exception as e:
        print(f"Error analyzing {file_path}: {e}")
        return None


def analyze_json_files(path):
    """Main function to analyze JSON files with AI insights"""
    # Find JSON files
    json_files = find_json_files(path)

    if not json_files:
        print("No JSON files found.")
        return None

    # Check if it's a single file or multiple files
    if len(json_files) == 1:
        # Single file - detailed analysis
        analysis = analyze_single_json_file(json_files[0])
        return [analysis] if analysis else None, JSONAnalyzerAI()
    else:
        # Multiple files - overview analysis
        print(f"\nFound {len(json_files)} JSON files:")
        for file_path in json_files[:10]:
            file_size = os.path.getsize(file_path) / 1024
            print(f"  {os.path.basename(file_path)} ({file_size:.1f} KB)")

        if len(json_files) > 10:
            print(f"  ... and {len(json_files) - 10} more files")

        # Initialize AI analyzer
        ai_analyzer = JSONAnalyzerAI()
        all_analyses = []

        print("\nStarting analysis...")

        for file_path in json_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    data = json.load(file)

                # Analyze structure
                structure_info = ai_analyzer.analyze_json_structure(data)

                # Extract all data
                extracted_data = ai_analyzer.extract_all_data(data)

                # Detect anomalies
                anomalies = ai_analyzer.detect_anomalies_statistical(
                    extracted_data['numeric'])

                # Generate AI insights
                insights = ai_analyzer.generate_ai_insights(
                    structure_info, extracted_data)

                file_analysis = {
                    'file_path': file_path,
                    'file_name': os.path.basename(file_path),
                    'file_size_kb': os.path.getsize(file_path) / 1024,
                    'structure_info': structure_info,
                    'extracted_data': extracted_data,
                    'anomalies': anomalies,
                    'insights': insights,
                    'data_sample': data
                }

                all_analyses.append(file_analysis)

                print(f"\n{os.path.basename(file_path)}:")
                for insight in insights[:2]:  # Show first 2 insights
                    print(f"  - {insight}")

            except Exception as e:
                print(f"Error analyzing {file_path}: {e}")
                continue

        return all_analyses, ai_analyzer


def create_comprehensive_report(analyses, analyzer, output_directory, single_file=False):
    """Create comprehensive Excel report with all analysis results"""
    if single_file and analyses:
        filename = f"detailed_analysis_{os.path.splitext(analyses[0]['file_name'])[0]}.xlsx"
    else:
        filename = "ai_json_analysis_report.xlsx"

    output_excel = os.path.join(output_directory, filename)

    print(f"\nCreating report: {output_excel}")

    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:

        # Sheet 1: File Overview
        overview_data = []
        for analysis in analyses:
            overview_data.append({
                'File Name': analysis['file_name'],
                'File Size (KB)': analysis['file_size_kb'],
                'Total Keys': analyzer._count_total_keys(analysis['structure_info']),
                'Max Depth': analyzer._get_max_depth(analysis['structure_info']),
                'Numeric Fields': len(analysis['extracted_data']['numeric']),
                'Text Fields': len(analysis['extracted_data']['string']),
                'Timestamp Fields': len(analysis['extracted_data']['timestamps']),
                'Identifier Fields': len(analysis['extracted_data']['identifiers']),
                'Anomalies Found': len(analysis['anomalies']),
                'Top Insights': ' | '.join(analysis['insights'][:2])
            })

        overview_df = pd.DataFrame(overview_data)
        overview_df.to_excel(writer, sheet_name='File Overview', index=False)

        # Sheet 2: AI Insights Summary
        insights_data = []
        for analysis in analyses:
            for i, insight in enumerate(analysis['insights']):
                insights_data.append({
                    'File Name': analysis['file_name'],
                    'Insight Number': i + 1,
                    'AI Insight': insight
                })

        insights_df = pd.DataFrame(insights_data)
        insights_df.to_excel(writer, sheet_name='AI Insights', index=False)

        # Sheet 3: Structure Details (only for single file analysis)
        if single_file and analyses:
            analysis = analyses[0]
            structure_data = []

            def extract_structure_details(structure_info, parent_path=""):
                current_path = structure_info['path']
                structure_data.append({
                    'Field Path': current_path,
                    'Data Type': structure_info['type'],
                    'Depth': structure_info.get('depth', 0),
                    'Detected Type': structure_info.get('detected_type', ''),
                    'Value Sample': str(structure_info.get('numeric_value', structure_info.get('string_value', structure_info.get('value', ''))))[:100]
                })

                if 'children' in structure_info:
                    for child in structure_info['children']:
                        extract_structure_details(child, current_path)

            extract_structure_details(analysis['structure_info'])
            structure_df = pd.DataFrame(structure_data)
            structure_df.to_excel(
                writer, sheet_name='Structure Details', index=False)

    print(f"Report saved to: {output_excel}")
    return output_excel


def main():
    """Main function to run the AI-powered JSON analyzer"""
    print("AI-Powered JSON Analysis Tool")
    print("=" * 60)

    # Get path from user
    path = get_user_input()

    # Check if user chose to exit
    if path is None:
        return False

    # Analyze JSON files
    results = analyze_json_files(path)

    if not results:
        return False

    analyses, analyzer = results

    if not analyses:
        print("No files were successfully analyzed")
        return False

    # Determine output directory
    if os.path.isfile(path):
        output_directory = os.path.dirname(path)
        single_file = True
    else:
        output_directory = path
        single_file = False

    # Create comprehensive report
    output_excel = create_comprehensive_report(
        analyses, analyzer, output_directory, single_file)

    # Print summary
    print("\nANALYSIS COMPLETE!")
    print("=" * 60)
    print(f"Files analyzed: {len(analyses)}")
    print(f"Report location: {output_excel}")

    total_anomalies = sum(len(analysis['anomalies']) for analysis in analyses)
    total_insights = sum(len(analysis['insights']) for analysis in analyses)

    print(f"AI Insights generated: {total_insights}")
    print(f"Anomalies detected: {total_anomalies}")

    if single_file:
        print("\nDetailed analysis completed for single file.")
    else:
        print(f"\nSample insights from first file:")
        analysis = analyses[0]
        for insight in analysis['insights'][:3]:
            print(f"  - {insight}")

    return True


if __name__ == "__main__":
    success = main()

    if success:
        print("\nAnalysis completed successfully!")
    else:
        print("\nAnalysis failed or was cancelled.")
