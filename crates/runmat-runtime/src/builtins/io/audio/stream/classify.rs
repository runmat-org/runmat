//! Bounded non-WAVE error classification. The historical MPEG test accepts a
//! valid frame at any offset after an optional ID3v2 header, so scan with a
//! three-byte overlap instead of buffering the entire file.

use super::*;

pub(super) async fn non_wave<R: Read + Seek>(
    file: &mut R,
    path: &Path,
    file_size: u64,
    magic: [u8; 4],
    cooperation: &mut AudioCooperation,
) -> BuiltinResult<&'static str> {
    if magic == *b"fLaC" || magic == *b"FORM" || magic == *b"OggS" {
        return Ok(COMPRESSED_AUDIO_ERROR);
    }
    let mut start = 0u64;
    if &magic[..3] == b"ID3" && file_size >= 10 {
        file.seek(SeekFrom::Start(0))
            .map_err(|source| io_error(path, source))?;
        let mut header = [0u8; 10];
        file.read_exact(&mut header)
            .map_err(|source| io_error(path, source))?;
        start = u64::try_from(skip_id3v2(&header)).expect("ID3 size fits u64");
    }
    if start > file_size {
        return Ok(UNSUPPORTED_AUDIO_ERROR);
    }
    file.seek(SeekFrom::Start(start))
        .map_err(|source| io_error(path, source))?;
    let mut buffer = [0u8; AUDIO_WORK_CHUNK + 3];
    let mut carry = 0usize;
    loop {
        cooperation.completed(0).await?;
        let read = file
            .read(&mut buffer[carry..])
            .map_err(|source| io_error(path, source))?;
        if read == 0 {
            break;
        }
        cooperation.completed(read).await?;
        let total = carry + read;
        if total >= 4 {
            for at in 0..=total - 4 {
                if buffer[at] == 0xff
                    && buffer[at + 1] & 0xe0 == 0xe0
                    && parse_mpeg_audio_header(&buffer[at..at + 4]).is_some()
                {
                    return Ok(COMPRESSED_AUDIO_ERROR);
                }
            }
        }
        carry = total.min(3);
        buffer.copy_within(total - carry..total, 0);
    }
    Ok(UNSUPPORTED_AUDIO_ERROR)
}

#[cfg(test)]
mod tests;
