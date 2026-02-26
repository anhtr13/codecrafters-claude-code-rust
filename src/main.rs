use async_openai::{Client, config::OpenAIConfig, error::OpenAIError};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, OpenOptions},
    io::Write,
    process,
};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

async fn request(client: &Client<OpenAIConfig>, messages: &[Value]) -> Result<Value, OpenAIError> {
    client
        .chat()
        .create_byot(json!({
            "messages": messages,
            "model": "anthropic/claude-haiku-4.5",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read"
                                }
                            },
                            "required": ["file_path"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path of the file to write to"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file"
                                }
                            }
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The command to execute"
                                }
                            }
                        }
                    }
                }
            ]
        }))
        .await
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    let mut recur = true;
    let mut messages: Vec<Value> = vec![json!({"role": "user", "content": args.prompt})];

    while recur {
        let response = request(&client, &messages).await?;
        let response_message = &response["choices"][0]["message"];
        messages.push(response_message.clone());

        if let Some(tool_calls) = response_message["tool_calls"].as_array() {
            let mut continue_recur = false;

            for tool_call in tool_calls {
                let name = tool_call["function"]["name"].as_str().unwrap();
                let id = tool_call["id"].as_str().unwrap();
                let args: Value =
                    serde_json::from_str(tool_call["function"]["arguments"].as_str().unwrap())?;

                match name {
                    "Read" => {
                        let file_path = args["file_path"].as_str().unwrap();
                        let content = fs::read_to_string(file_path)?;
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": content
                        }));
                        continue_recur = true;
                    }
                    "Write" => {
                        let file_path = args["file_path"].as_str().unwrap();
                        let content = args["content"].as_str().unwrap();
                        let mut file = OpenOptions::new()
                            .create(true)
                            .write(true)
                            .truncate(true)
                            .open(file_path)?;
                        write!(&mut file, "{content}")?;
                    }
                    "Bash" => {
                        let command = args["command"].as_str().unwrap();
                        let (cmd, arg) = command.split_once(' ').unwrap();
                        let output = process::Command::new(cmd).arg(arg).output()?;
                        let content = if !output.stderr.is_empty() {
                            output.stderr
                        } else {
                            output.stdout
                        };
                        let content = str::from_utf8(&content).unwrap();
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": content
                        }));
                        continue_recur = true;
                    }
                    _ => {}
                }
            }
            recur &= continue_recur;
        } else {
            if let Some(content) = response_message["content"].as_str() {
                println!("{}", content);
            }
            recur = false;
        }
    }

    Ok(())
}
