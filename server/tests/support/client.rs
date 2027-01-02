//! A small HTTP client that speaks the protocol by hand.
//!
//! Tests must be able to leave a connection at any moment, to send requests
//! that no proper client would send, and to see whether a stream ended the
//! way it should. That is easier with a plain socket than with a library.
//!
//! Every read has a time limit, so a server that never answers fails a test
//! instead of stopping it.
#![allow(dead_code)]

use std::{io, net::SocketAddr, time::Duration};

use serde_json::Value;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    time::timeout,
};

/// Longest time that anything in a test may take.
pub const PATIENCE: Duration = Duration::from_secs(60);

/// Waits for something, but not forever.
pub async fn soon<T>(future: impl Future<Output = T>) -> T {
    timeout(PATIENCE, future)
        .await
        .expect("this takes too long")
}

/// Opens a connection and sends a request with exactly these headers.
///
/// `Connection: close` and the length of the body are added.
pub async fn send(
    address: SocketAddr,
    line: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> TcpStream {
    let mut request = format!("{line} HTTP/1.1\r\nConnection: close\r\n");
    if !body.is_empty() {
        request += &format!("Content-Length: {}\r\n", body.len());
    }
    for (name, value) in headers {
        request += &format!("{name}: {value}\r\n");
    }
    request += "\r\n";
    let mut connection = soon(TcpStream::connect(address)).await.expect("connect");
    let bytes = [request.as_bytes(), body].concat();
    // A server that refuses a request early may close before all of it is sent.
    let _ = soon(connection.write_all(&bytes)).await;
    connection
}

/// Sends a JSON body to a path, with the headers of an ordinary client.
pub async fn send_json(address: SocketAddr, path: &str, body: &Value) -> TcpStream {
    let headers = [("Host", "localhost"), ("Content-Type", "application/json")];
    let line = format!("POST {path}");
    send(address, &line, &headers, body.to_string().as_bytes()).await
}

/// Sends a JSON body to a path and reads the head of the response.
pub async fn post(address: SocketAddr, path: &str, body: &Value) -> Reply {
    Reply::read(send_json(address, path, body).await).await
}

/// Fetches a path and reads the head of the response.
pub async fn get(address: SocketAddr, path: &str) -> Reply {
    let line = format!("GET {path}");
    Reply::read(send(address, &line, &[("Host", "localhost")], b"").await).await
}

/// How the end of a body is recognized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Remaining {
    /// A known number of bytes is still to come.
    Bytes(
        /// That number.
        usize,
    ),
    /// Chunks follow until an empty one.
    Chunks,
}

/// A response whose body is read bit by bit.
#[derive(Debug)]
pub struct Reply {
    /// Status code.
    pub status: u16,
    /// Header names in lower case, and values.
    headers: Vec<(String, String)>,
    /// The open connection.
    connection: BufReader<TcpStream>,
    /// What is left of the body.
    remaining: Remaining,
    /// Text of a stream that belongs to no finished event yet.
    text: String,
}

/// Reads one line without its line break; an error if the connection ends.
async fn line(connection: &mut BufReader<TcpStream>) -> io::Result<String> {
    let mut line = String::new();
    let read = soon(connection.read_line(&mut line)).await?;
    match line.strip_suffix("\r\n") {
        Some(line) if read > 0 => Ok(line.to_owned()),
        _ => Err(io::ErrorKind::UnexpectedEof.into()),
    }
}

impl Reply {
    /// Reads the status and the headers.
    pub async fn read(connection: TcpStream) -> Self {
        Self::try_read(connection).await.expect("a response")
    }

    /// Reads the status and the headers, unless the connection ends first.
    pub async fn try_read(connection: TcpStream) -> io::Result<Self> {
        let mut connection = BufReader::new(connection);
        let first = line(&mut connection).await?;
        let status = first.split(' ').nth(1).expect("a status line");
        let status = status.parse().expect("a status code");
        let mut headers = Vec::new();
        loop {
            let line = line(&mut connection).await?;
            if line.is_empty() {
                break;
            }
            let (name, value) = line.split_once(':').expect("a header");
            headers.push((name.to_ascii_lowercase(), value.trim().to_owned()));
        }
        let mut reply = Self {
            status,
            headers,
            connection,
            remaining: Remaining::Bytes(0),
            text: String::new(),
        };
        if reply.header("transfer-encoding") == Some("chunked") {
            reply.remaining = Remaining::Chunks;
        } else if let Some(length) = reply.header("content-length") {
            reply.remaining = Remaining::Bytes(length.parse().expect("a length"));
        }
        Ok(reply)
    }

    /// Returns a header by its name in lower case.
    pub fn header(&self, name: &str) -> Option<&str> {
        let header = self.headers.iter().find(|(other, _)| other == name);
        header.map(|(_, value)| value.as_str())
    }

    /// Reads the next part of the body; `None` at its proper end.
    ///
    /// A connection that is cut before is an error.
    pub async fn part(&mut self) -> io::Result<Option<Vec<u8>>> {
        let size = match self.remaining {
            Remaining::Bytes(size) => size,
            Remaining::Chunks => {
                let size = line(&mut self.connection).await?;
                usize::from_str_radix(&size, 16).expect("the size of a chunk")
            }
        };
        let mut data = vec![0; size];
        soon(self.connection.read_exact(&mut data)).await?;
        if self.remaining == Remaining::Chunks {
            line(&mut self.connection).await?;
        }
        if size == 0 || self.remaining != Remaining::Chunks {
            self.remaining = Remaining::Bytes(0);
        }
        Ok((size > 0).then_some(data))
    }

    /// Reads the rest of the body as text.
    pub async fn whole(mut self) -> String {
        let mut body = Vec::new();
        while let Some(part) = self.part().await.expect("a complete body") {
            body.extend(part);
        }
        String::from_utf8(body).expect("a text")
    }

    /// Reads the rest of the body as JSON.
    pub async fn json(self) -> Value {
        let text = self.whole().await;
        serde_json::from_str(&text).unwrap_or_else(|error| panic!("{error}: {text}"))
    }

    /// Reads the next server-sent event; `None` at the proper end.
    ///
    /// Comments, which only keep the connection alive, are skipped.
    pub async fn event(&mut self) -> io::Result<Option<String>> {
        loop {
            while let Some((event, rest)) = self.text.split_once("\n\n") {
                let data = event.strip_prefix("data: ").map(str::to_owned);
                assert!(data.is_some() || event.starts_with(':'), "{event:?}");
                self.text = rest.to_owned();
                if data.is_some() {
                    return Ok(data);
                }
            }
            let Some(part) = self.part().await? else {
                assert_eq!(self.text, "", "the stream ended within an event");
                return Ok(None);
            };
            // Events are written whole, so no character is cut.
            self.text += std::str::from_utf8(&part).expect("a text");
        }
    }

    /// Reads all JSON events and checks that the stream ends properly.
    pub async fn events(mut self) -> Vec<Value> {
        let mut events = Vec::new();
        loop {
            let event = self.event().await.expect("a complete stream");
            match event.expect("the end of a stream is announced").as_str() {
                "[DONE]" => break,
                event => events.push(serde_json::from_str(event).expect("JSON")),
            }
        }
        assert_eq!(self.event().await.expect("a complete stream"), None);
        events
    }
}
