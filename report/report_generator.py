import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def generate_report_files(result, save_dir):
    """
    Generate CSV, JSON, and PDF reports from analysis results.
    Includes error handling for robust report generation.
    """
    try:
        video_id = result.get("video_id", "unknown")
        summary = result.get("summary", {})
        frame_data = result.get("frame_data", [])
        
        # Generate CSV report
        try:
            if frame_data:
                df = pd.DataFrame(frame_data)
                csv_path = os.path.join(save_dir, "results.csv")
                df.to_csv(csv_path, index=False)
                print(f"CSV report saved: {csv_path}")
            else:
                print("No frame data available for CSV report")
        except Exception as e:
            print(f"Error generating CSV report: {str(e)}")
        
        # Generate JSON summary
        try:
            json_path = os.path.join(save_dir, "summary.json")
            with open(json_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"JSON summary saved: {json_path}")
        except Exception as e:
            print(f"Error generating JSON summary: {str(e)}")

        # Generate PDF report
        try:
            pdf_path = os.path.join(save_dir, f"{video_id}.pdf")
            with PdfPages(pdf_path) as pdf:
                # Summary text page
                plt.figure(figsize=(8, 6))
                plt.axis('off')
                plt.title("Exercise Analysis Report", fontsize=16, fontweight='bold', pad=20)
                
                # Build summary text
                summary_lines = [f"Video ID: {video_id}", ""]
                
                if "error" in result:
                    summary_lines.extend([
                        "ERROR OCCURRED DURING ANALYSIS:",
                        f"Error: {result['error']}",
                        "",
                        "Please check your video file and try again."
                    ])
                else:
                    for ex, data in summary.items():
                        summary_lines.extend([
                            f"Exercise: {ex.upper()}",
                            f"  Total reps: {data.get('total_reps', 0)}",
                            f"  Good form reps: {data.get('good_form_reps', 0)}",
                            f"  Form accuracy: {data.get('good_form_reps', 0) / max(data.get('total_reps', 1), 1) * 100:.1f}%",
                            f"  Issues: {', '.join(data.get('common_issues', [])) or 'None'}",
                            ""
                        ])
                    
                    # Add video info if available
                    video_info = result.get("video_info", {})
                    if video_info:
                        summary_lines.extend([
                            "Video Information:",
                            f"  Duration: {video_info.get('duration_seconds', 0):.1f} seconds",
                            f"  Total frames: {video_info.get('total_frames', 0)}",
                            f"  Frames analyzed: {video_info.get('frames_analyzed', 0)}",
                            f"  Analysis success rate: {video_info.get('frames_analyzed', 0) / max(video_info.get('total_frames', 1), 1) * 100:.1f}%"
                        ])
                
                summary_text = "\n".join(summary_lines)
                plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
                        va="top", fontsize=11, fontfamily='monospace')
                pdf.savefig(bbox_inches='tight')
                plt.close()
                
                # Create charts if we have frame data
                if frame_data and not result.get("error"):
                    try:
                        df = pd.DataFrame(frame_data)
                        
                        # Exercise count over time
                        plt.figure(figsize=(10, 6))
                        
                        for exercise in df['exercise'].unique():
                            exercise_data = df[df['exercise'] == exercise]
                            plt.plot(exercise_data['frame_index'], exercise_data['rep_id'], 
                                   marker='o', label=f"{exercise.title()} Count", linewidth=2)
                        
                        plt.xlabel("Frame Index")
                        plt.ylabel("Repetition Count")
                        plt.title("Exercise Repetitions Over Time")
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        pdf.savefig(bbox_inches='tight')
                        plt.close()
                        
                    except Exception as e:
                        print(f"Error generating charts: {str(e)}")
            
            print(f"PDF report saved: {pdf_path}")
            
        except Exception as e:
            print(f"Error generating PDF report: {str(e)}")
            
    except Exception as e:
        print(f"Error in report generation: {str(e)}")
        # Create minimal error report
        try:
            error_path = os.path.join(save_dir, "error_report.txt")
            with open(error_path, "w") as f:
                f.write(f"Error occurred during report generation:\n{str(e)}\n")
                f.write(f"Result data: {str(result)}")
            print(f"Error report saved: {error_path}")
        except:
            pass
