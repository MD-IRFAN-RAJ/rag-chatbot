import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def create_sample_pdf(output_filename="quantum_project_aurora.pdf"):
    print(f"Generating sample PDF: {output_filename}...")
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=72
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Styles for a premium-looking PDF
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=20,
        alignment=0  # Left-aligned
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#64748B'),
        spaceAfter=30
    )
    
    h1_style = ParagraphStyle(
        'Heading1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor('#334155'),
        spaceAfter=12
    )
    
    bullet_style = ParagraphStyle(
        'BulletText',
        parent=body_style,
        leftIndent=20,
        bulletIndent=10,
        spaceAfter=6
    )
    
    story = []
    
    # Document Title and Metadata
    story.append(Paragraph("Project Aurora: System Specifications & Operations", title_style))
    story.append(Paragraph("Classification Level: TOP SECRET // QUANTUM DYNAMICS GROUP", subtitle_style))
    story.append(Spacer(1, 10))
    
    # Section 1: Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(
        "Project Aurora was officially initiated on <b>November 14, 2028</b> by the <b>Quantum Dynamics Group</b>. "
        "The project's objective is to construct a stable, fault-tolerant quantum computing infrastructure capable of simulating "
        "molecular bonding at a microscopic scale. The main research laboratory and quantum containment facilities are "
        "located in <b>Tromsø, Norway</b>, chosen for its geographical stability and access to geothermal energy systems.",
        body_style
    ))
    
    # Section 2: Core Hardware Specifications
    story.append(Paragraph("2. Core Hardware Specifications", h1_style))
    story.append(Paragraph(
        "The core processor, designated <b>Aurora-Q1</b>, is built on a 128-qubit superconducting transmon array architecture. "
        "To suppress thermal noise and maintain quantum state coherence, the processor is hosted in a custom dilution refrigerator.",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Operating Temperature:</b> The Aurora-Q1 processor operates at a nominal temperature of <b>0.015 Kelvin</b> (15 mK). "
        "Any temperature fluctuation exceeding 0.002 Kelvin triggers an automatic system lockdown to prevent dephasing.",
        bullet_style
    ))
    story.append(Paragraph(
        "• <b>Qubit Coherence Time:</b> The average T1 coherence time is 180 microseconds, and the T2 phase coherence time is 220 microseconds.",
        bullet_style
    ))
    story.append(Paragraph(
        "• <b>Control Gate Fidelity:</b> Single-qubit gates demonstrate a fidelity of 99.98%, while two-qubit CZ gates operate at 99.72% fidelity.",
        bullet_style
    ))
    
    # Section 3: Security & Encryption Protocols
    story.append(Paragraph("3. Security & Encryption Protocols", h1_style))
    story.append(Paragraph(
        "Due to the highly sensitive nature of quantum state simulation, all network communications, diagnostic data transfers, "
        "and codebase directories are protected by quantum-resistant encryption. "
        "The encryption protocol used is <b>Aegis-9</b>, which employs 4096-bit lattice-based key pairs to safeguard data against "
        "classical and future quantum decryption attacks.",
        body_style
    ))
    
    # Section 4: Leadership and Staff
    story.append(Paragraph("4. Project Leadership", h1_style))
    story.append(Paragraph(
        "The director and head of Project Aurora is <b>Dr. Elena Vance</b>. Dr. Vance has over 15 years of experience in "
        "low-temperature physics and quantum information theory. All operational inquiries and authorization overrides "
        "must be signed off by Dr. Vance.",
        body_style
    ))
    
    story.append(Spacer(1, 20))
    story.append(Paragraph("<i>End of Document - Reference ID: PA-2028-V9</i>", subtitle_style))
    
    doc.build(story)
    print(f"Sample PDF successfully generated as: {os.path.abspath(output_filename)}")

if __name__ == "__main__":
    create_sample_pdf()
