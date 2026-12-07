# For grabbing footage using a USB video grabber from a real CD-i from the CVBS port

Keep in mind that some USB video grabbers don't understand non-interlaced video.
We have to fix this in the recording afterwards

Only video

    ffmpeg -y -f v4l2 -input_format yuyv422 -standard PAL \
        -video_size 720x576 -framerate 25 -i /dev/video0 \
        -fps_mode passthrough recording.mkv

Video and Audio

    ffmpeg -y \
        -thread_queue_size 512 -f v4l2 -standard PAL \
        -input_format yuyv422 -video_size 720x576 -framerate 25 \
        -i /dev/video0 \
        -thread_queue_size 512 -f alsa -ac 2 -ar 48000 \
        -i plughw:3,0 -map 0:v:0 -map 1:a:0 \
        -fps_mode passthrough recording.mkv
    
For fixing the forced interlaced video

    ffmpeg -i recording.mkv \
        -vf separatefields -fps_mode passthrough \
        recording_fixed.mkv

For fixing the forced interlaced video with line doubling

    ffmpeg -i recording.mkv \
        -vf "separatefields,scale=iw:ih*2:flags=neighbor" \
        -fps_mode passthrough recording_fixed.mkv

